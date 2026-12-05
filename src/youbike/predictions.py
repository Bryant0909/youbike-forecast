"""
phase 5-1：上線預測紀錄的讀取與對答案（把預測跟 30 分鐘後的實際車數配對）。

┌─ 這個模組要做什麼 ─────────────────────────────────────────────────┐
│ phase 4 上線後，每 5 分鐘會把當下的預測存進 data 分支的 predictions/。│
│ 要知道模型在真實世界裡到底準不準，不能只靠當時的測試集 ——          │
│ 必須拿當時真的預測出來的機率，去對「30 分鐘後實際剩下幾台車」。      │
│                                                                    │
│ 這個模組把「讀預測紀錄」和「配對 30 分鐘後的實際答案」包成統一入口， │
│ 之後 phase 5-2 成績單、5-3 校正檢查、5-4 失敗案例全都共用同一份資料，│
│ 保證大家用同一把尺、不會各寫一套對出不一樣的結果。                  │
└────────────────────────────────────────────────────────────────────┘

┌─ 跟離線訓練（dataset.make_labels）保持完全一致的規則 ──────────────┐
│ 1. 答案時間 = src_time + 30 分鐘，容許前後 ±2.5 分鐘內找最近一筆快照 │
│ 2. 跨午夜處理：例如 11/28 23:45 的預測，答案在 11/29 00:15，        │
│    load_outcomes() 會自動多讀隔天（end + 1 天）的快照，不會漏掉午夜 │
│ 3. 停用中的站（is_active == 0）不算有效答案，跟訓練期一樣跳過        │
│ 4. 找不到的原因分開統計：                                          │
│    - 「剛預測還沒到 30 分鐘」（資料尾端正常現象）                   │
│    - 「中間資料空洞或站點暫時停用」（真正的缺漏）                   │
└────────────────────────────────────────────────────────────────────┘

用法：

    from youbike.predictions import load_predictions, match_outcomes, load_outcomes

    # 最常用：一行讀出上線預測並對好 30 分鐘後的答案
    df = load_outcomes(start="2026-11-22", end="2026-12-04")

    # 也可以直接執行看目前累積了多少預測、對得到幾成：
    #     python -m youbike.predictions
"""

import os

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from youbike.data import (
    TAIPEI_TZ,
    DataNotFound,
    available_days,
    default_data_dir,
    load_snapshots,
    load_stations,
)
from youbike.dataset import HORIZON_MIN, TOLERANCE_MIN


# ---------------------------------------------------------------------------
# 1. 讀取上線預測紀錄（predictions/）
# ---------------------------------------------------------------------------

def load_predictions(start=None, end=None, model_version=None,
                     with_station_info=False, data_dir=None, verbose=True):
    """
    讀出指定日期範圍的上線預測紀錄，回傳 pandas DataFrame。

    跟 load_snapshots() / load_weather() 一樣，會自動吸收「已壓縮的日檔」與
    「當天的 5 分鐘小檔」兩種形式，並且去除重複的 (站, 時間)。

    參數：
        start, end         日期字串 'YYYY-MM-DD'（台北時間），含頭含尾。None = 不限制
        model_version      只要哪個（或哪幾個）模型版本的預測，例如 "2026-11-21"。
                           之後每月重訓有新版本時，可以用這個拆開比對。
        with_station_info  要不要把站名、行政區、經緯度 join 進來（分區統計用）
        data_dir           資料資料夾（預設自動找 data-branch/ 或 YOUBIKE_DATA_DIR）
        verbose            要不要印讀取摘要

    回傳的欄位：
        station_id         站點編號
        src_time           快照產生時間（UTC）—— 預測當下看到的車況時刻
        bikes_available    預測當下的可借車輛數
        prob               模型預測「30 分鐘後可借 <= 1」的機率
        alert              當時網頁有沒有亮起高風險警告（prob >= 警告門檻）
        model_version      產生這筆預測的模型版本
        predicted_at       實際算完這筆預測的時間（UTC）
        time_taipei        src_time 的台北時間
        date, hour, minute, weekday, is_weekend
                           src_time 對應的台北日期、時、分、星期幾、是否週末
        predict_lag_sec    predicted_at - src_time（秒）：資料產生到預測寫出的延遲
    """
    data_dir = data_dir or default_data_dir()
    pred_dir = os.path.join(data_dir, "predictions")
    if not os.path.isdir(pred_dir):
        raise DataNotFound("找不到預測紀錄資料夾：{}".format(pred_dir))

    all_days = available_days(data_dir, subdir="predictions")
    days = list(all_days)
    if start:
        days = [d for d in days if d["date"] >= start]
    if end:
        days = [d for d in days if d["date"] <= end]

    if not days:
        raise DataNotFound(
            "指定範圍（start={}, end={}）內沒有任何預測紀錄。"
            "有紀錄的日子：{}".format(start, end, [d["date"] for d in all_days]))

    # 如果有指定 model_version，讀檔時直接用 PyArrow 過濾
    if model_version is not None:
        versions = [model_version] if isinstance(model_version, str) else list(model_version)
        ver_set = pa.array(versions, type=pa.string())
    else:
        ver_set = None

    tables = []
    for day in days:
        for path in day["paths"]:
            t = pq.read_table(path)
            if ver_set is not None:
                t = t.filter(pc.is_in(t.column("model_version"), value_set=ver_set))
            if t.num_rows:
                tables.append(t)

    if not tables:
        raise DataNotFound("篩選 model_version={} 之後沒有任何預測紀錄".format(model_version))

    df = pa.concat_tables(tables).to_pandas()

    # 壓縮做到一半中斷時，同一天可能同時有日檔與小檔，造成同一筆預測出現兩次
    dup = df.duplicated(subset=["station_id", "src_time"], keep="first")
    if dup.any():
        if verbose:
            print("注意：預測紀錄有 {} 列重複的 (站, 時間)，已保留第一筆".format(int(dup.sum())))
        df = df[~dup].copy()

    # 補上跟 load_snapshots() 一致的時間欄位，方便後續分時段、分日統計
    local = df["src_time"].dt.tz_convert(TAIPEI_TZ)
    df["time_taipei"] = local
    df["date"] = local.dt.strftime("%Y-%m-%d")
    df["hour"] = local.dt.hour.astype("int8")
    df["minute"] = local.dt.minute.astype("int8")
    df["weekday"] = local.dt.weekday.astype("int8")
    df["is_weekend"] = df["weekday"] >= 5
    df["predict_lag_sec"] = (
        (df["predicted_at"] - df["src_time"]).dt.total_seconds().round().astype("int32")
    )

    if with_station_info:
        st = load_stations(data_dir)[
            ["station_id", "name", "district", "address", "lat", "lon"]
        ]
        df = df.merge(st, on="station_id", how="left")
        missing = int(df["district"].isna().sum())
        if missing and verbose:
            print("注意：有 {} 列預測找不到對應的站點基本資料".format(missing))

    df = df.sort_values(["station_id", "src_time"]).reset_index(drop=True)

    if verbose:
        vers = sorted(df["model_version"].dropna().unique().tolist())
        print("讀取預測紀錄：{:,} 列、{} 站、{} 天（{} ~ {}），模型版本：{}".format(
            len(df), df["station_id"].nunique(), df["date"].nunique(),
            df["date"].min(), df["date"].max(), ", ".join(vers)))
    return df


# ---------------------------------------------------------------------------
# 2. 把預測紀錄配對到 30 分鐘後的實際快照（純函式，方便單元測試）
# ---------------------------------------------------------------------------

def _to_utc_ms(series):
    """把時間欄位統一轉成 UTC 毫秒精度，避免 merge_asof 因 ms / ns 精度不同而報錯。"""
    s = pd.to_datetime(series, utc=True)
    return s.dt.as_unit("ms")


def match_outcomes(predictions, snapshots, threshold=1,
                   horizon_min=HORIZON_MIN, tolerance_min=TOLERANCE_MIN,
                   drop_unmatched=True, verbose=True):
    """
    把每一筆上線預測（station_id, src_time）配上 t + horizon_min 時的實際車數。

    配對規則跟 dataset.make_labels() 完全相同：
      - 目標時刻 = src_time + horizon_min（預設 30 分鐘）
      - 在同一個站的快照裡，找距離目標時刻最近、且差距 <= tolerance_min（預設 ±2.5 分鐘）的那一筆
      - 找不到就標成沒有答案（drop_unmatched=True 時跳過，False 時保留成空值）

    參數：
        predictions     load_predictions() 的結果（或有 station_id, src_time 的表）
        snapshots       load_snapshots() 的結果（至少要有 station_id, src_time, bikes_available）
        threshold       主目標門檻：bikes_future <= threshold（預設 1，即 <= 1 台）
        horizon_min     往後看幾分鐘（預設 30）
        tolerance_min   配對容許誤差（預設 ±2.5 分鐘）
        drop_unmatched  要不要丟掉找不到答案的列（預設 True，跟 make_labels 一致）
        verbose         要不要印配對率與缺答案原因拆解

    新增的欄位：
        label_time      實際對到的未來快照時間（UTC）
        label_gap_sec   label_time - (src_time + horizon_min) 的秒數（理想是 0）
        bikes_future    t + 30 分鐘時的實際可借車輛數
        y               主目標答案：bikes_future <= threshold（預設 <= 1）
        y_le0           輔助指標答案：bikes_future <= 0（字面上的完全沒車）
        target_hour, target_minute, target_weekday, target_is_weekend
                        答案時刻（src_time + 30 分鐘）的台北時間資訊，
                        讓 evaluate.is_peak() 和 scorecard() 可以直接套用
    """
    horizon = pd.Timedelta(minutes=horizon_min)
    tol = pd.Timedelta(minutes=tolerance_min)

    left = predictions.copy()

    # 空表保護：如果沒有任何預測，直接補齊欄位形狀回傳
    if left.empty:
        out = left.copy()
        out["label_time"] = pd.Series(dtype="datetime64[ms, UTC]")
        out["label_gap_sec"] = pd.Series(dtype="float32")
        out["bikes_future"] = pd.Series(dtype="int16" if drop_unmatched else "Int16")
        out["y"] = pd.Series(dtype="bool" if drop_unmatched else "boolean")
        out["y_le0"] = pd.Series(dtype="bool" if drop_unmatched else "boolean")
        for col in ("target_hour", "target_minute", "target_weekday"):
            out[col] = pd.Series(dtype="int8")
        out["target_is_weekend"] = pd.Series(dtype="bool")
        return out

    # 記錄原本位置，方便配對完照標準順序排好
    left_src = _to_utc_ms(left["src_time"])
    left["_want"] = _to_utc_ms(left_src + horizon)

    if snapshots is None or snapshots.empty:
        # 完全沒有快照可對：所有列都標成找不到答案
        merged = left.copy()
        merged["label_time"] = pd.Series(pd.NaT, index=merged.index, dtype="datetime64[ms, UTC]")
        merged["bikes_future"] = pd.Series(float("nan"), index=merged.index)
        max_snap_time = None
    else:
        right = snapshots[["station_id", "src_time", "bikes_available"]].copy()
        right["label_time"] = _to_utc_ms(right["src_time"])
        right = right[["station_id", "label_time", "bikes_available"]].rename(
            columns={"bikes_available": "bikes_future"}
        )
        # 確保快照這邊 (station_id, label_time) 沒有重複，避免 merge_asof 行為不確定
        right = right.drop_duplicates(subset=["station_id", "label_time"], keep="first")
        max_snap_time = right["label_time"].max()

        merged = pd.merge_asof(
            left.sort_values("_want"),
            right.sort_values("label_time"),
            left_on="_want",
            right_on="label_time",
            by="station_id",
            direction="nearest",
            tolerance=tol,
        )

    has_label = merged["bikes_future"].notna()

    if verbose:
        n = len(merged)
        k = int(has_label.sum())
        n_miss = n - k
        msg = "預測對答案：{:,} 筆裡有 {:,} 筆對到 {} 分鐘後的實際車數（{:.2f}%）".format(
            n, k, horizon_min, (k / n * 100) if n else 0.0)
        if n_miss > 0:
            # 把沒對到的原因分成兩類：
            #   1. 還沒過 30 分鐘（資料最尾端，答案根本還沒發生）
            #   2. 中間空洞或該站 30 分鐘後暫時停用（真正的缺漏）
            if max_snap_time is None:
                n_tail, n_gap = n_miss, 0
            else:
                is_tail = (~has_label) & (merged["_want"] > max_snap_time + tol)
                n_tail = int(is_tail.sum())
                n_gap = n_miss - n_tail
            msg += "；未對到 {:,} 筆（尾端未滿 {} 分鐘：{:,}、中間空洞／停用：{:,}）".format(
                n_miss, horizon_min, n_tail, n_gap)
        print(msg)

    # 算實際對到的時間跟「正好 30 分鐘後」差了幾秒（正值代表晚幾秒，負值代表早幾秒）
    merged["label_gap_sec"] = (
        (merged["label_time"] - merged["_want"]).dt.total_seconds().astype("float32")
    )

    if drop_unmatched:
        out = merged[has_label].drop(columns="_want").copy()
        out["bikes_future"] = out["bikes_future"].astype("int16")
        out["y"] = (out["bikes_future"] <= threshold).astype(bool)
        out["y_le0"] = (out["bikes_future"] <= 0).astype(bool)
    else:
        out = merged.drop(columns="_want").copy()
        out["bikes_future"] = out["bikes_future"].astype("Int16")
        # 用 nullable boolean，讓沒答案的列保持 <NA> 而不是被誤當成 False
        out["y"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
        out.loc[has_label, "y"] = out.loc[has_label, "bikes_future"] <= threshold
        out["y_le0"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
        out.loc[has_label, "y_le0"] = out.loc[has_label, "bikes_future"] <= 0

    # 答案時刻（t + 30 分鐘）的台北時間欄位 —— 跟 dataset.make_labels() 一模一樣，
    # 這樣 evaluate.is_peak() 和 scorecard() 可以直接拿這張表來算分數
    target_local = (_to_utc_ms(out["src_time"]) + horizon).dt.tz_convert(TAIPEI_TZ)
    out["target_hour"] = target_local.dt.hour.astype("int8")
    out["target_minute"] = target_local.dt.minute.astype("int8")
    out["target_weekday"] = target_local.dt.weekday.astype("int8")
    out["target_is_weekend"] = out["target_weekday"] >= 5

    return out.sort_values(["station_id", "src_time"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. 方便入口：從硬碟一次讀預測 + 快照並對好答案
# ---------------------------------------------------------------------------

def load_outcomes(start=None, end=None, model_version=None, threshold=1,
                  horizon_min=HORIZON_MIN, tolerance_min=TOLERANCE_MIN,
                  with_station_info=True, drop_unmatched=True,
                  data_dir=None, verbose=True):
    """
    一行完成「讀預測紀錄 → 自動讀涵蓋跨午夜的快照 → 對好 30 分鐘後的答案」。

    【為什麼快照的結束日期要自動加一天？】
    假設你想看 end="2026-11-28" 的上線表現，當天 23:35 ~ 23:55 的預測，
    它們的 30 分鐘後答案會落在 11/29 00:05 ~ 00:25。
    如果快照只讀到 11/28，每天最後半小時就會全部對不到答案。
    所以這裡自動多讀隔天（end + 1 天）的快照（如果隔天還沒到，load_snapshots 會自然只讀到最新那天）。
    """
    data_dir = data_dir or default_data_dir()
    preds = load_predictions(
        start=start, end=end, model_version=model_version,
        with_station_info=with_station_info, data_dir=data_dir, verbose=verbose,
    )

    # 算出需要讀的快照日期範圍：從預測第一天到「預測最後一天 + 1 天」（涵蓋跨午夜）
    snap_start = preds["date"].min()
    snap_end = (pd.Timestamp(preds["date"].max()) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # 只讀預測裡真的出現過的站（比用行政區篩更安全，就算站點微調也不會漏）
    station_ids = sorted(preds["station_id"].unique().tolist())

    # 跟訓練期（make_labels）一致：include_inactive=False，停用中的站不當成有效答案
    snaps = load_snapshots(
        start=snap_start, end=snap_end, station_ids=station_ids,
        include_inactive=False, with_station_info=False,
        data_dir=data_dir, verbose=False,
    )

    return match_outcomes(
        preds, snaps, threshold=threshold,
        horizon_min=horizon_min, tolerance_min=tolerance_min,
        drop_unmatched=drop_unmatched, verbose=verbose,
    )


# ---------------------------------------------------------------------------
# 直接執行：快速盤點目前所有上線預測的對答案狀況
# ---------------------------------------------------------------------------

def summary(data_dir=None):
    """印出目前已累積的上線預測與逐日對答案成功率。"""
    data_dir = data_dir or default_data_dir()
    df = load_outcomes(drop_unmatched=False, with_station_info=False,
                       data_dir=data_dir, verbose=True)

    print()
    print("{:<12} {:>8} {:>8} {:>8} {:>10} {:>10}".format(
        "日期", "預測筆數", "對到答案", "配對率", "平均延遲", "發生率(<=1)"))
    print("-" * 64)

    for date, g in df.groupby("date"):
        n = len(g)
        matched = g["bikes_future"].notna()
        k = int(matched.sum())
        rate = 100.0 * k / n if n else 0.0
        lag = g["predict_lag_sec"].median()
        pos = float(g.loc[matched, "y"].mean()) * 100 if k else 0.0
        print("{:<12} {:>8,} {:>8,} {:>7.2f}% {:>8.0f}秒 {:>9.1f}%".format(
            date, n, k, rate, lag, pos))


if __name__ == "__main__":
    summary()
