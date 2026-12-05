"""
phase 5-2：上線真實成績單的計算模組（純函式，方便腳本、notebook 與測試共用）。

┌─ 為什麼離線測試以外，還要算「實際亮燈精確率／召回率」──────────────┐
│ 離線評估時，PR-AUC 和 recall@P70 是在「整段資料上挑出最剛好的門檻」 │
│ 算出來的。但真的上線之後，網頁上亮紅燈用的是「上線前就鎖死的門檻」   │
│ （model_card.json 裡的 alert_threshold = 0.456，當時對應 70% 精確率）。│
│                                                                    │
│ 所以上線追蹤要同時看兩件事：                                        │
│   1. 排序能力（PR-AUC、recall@P70）：模型給的風險高低順序還準不準？  │
│      並跟 Baseline「維持現狀」放在同一張表比較。                     │
│   2. 實際亮燈表現（alert == True 的精確率與召回率）：                │
│      上線前鎖死的那個門檻，在真實世界裡是不是真的有約 70% 精確率？   │
│      如果掉到 55% 或衝到 85%，就代表門檻或機率分布已經漂移了。       │
└────────────────────────────────────────────────────────────────────┘

用法：

    from youbike.predictions import load_outcomes
    from youbike.online_eval import online_scorecard, alert_scorecard, daily_scorecard

    df = load_outcomes(start="2026-11-22", end="2026-12-04")
    sc = online_scorecard(df)       # 全天／尖峰／大安區／校區：PR-AUC、recall@P60/70/80
    al = alert_scorecard(df)        # 實際亮燈（alert=True）vs 直接照抄現在的精確率與召回率
    dy = daily_scorecard(df)        # 逐日成績趨勢
"""

import numpy as np
import pandas as pd

from youbike.baselines import persistence_score
from youbike.calendar_tw import is_offday
from youbike.evaluate import (
    average_precision,
    is_peak,
    precision_recall_at,
    recall_at_precision,
    scorecard,
)

# 跟 train_model.py 一致：主指標看 P70，同時報 P60、P80 參考
MIN_PRECISIONS = (0.6, 0.7, 0.8)

# 跟 site/app.js 裡的 MID_PROB 一致：「可能借不到（黃燈）」的下限
MID_RISK_PROB = 0.2

# 星期幾的中文標籤（pandas weekday：0=週一 ... 6=週日）
WEEKDAY_ZH = ("一", "二", "三", "四", "五", "六", "日")


def online_subsets(df):
    """
    上線成績單要拆開看的子集合 —— 跟 train_model.py 維持同一把尺。

    為什麼一定要分開看？
    phase 1-3 EDA 發現大安區（早上空）與臺大校區（晚上空）節奏相反，
    校區晚上一空就是好幾小時、天生比較好猜。只看全天平均，可能會被校區的高分掩蓋掉大安區的問題。
    """
    out = {
        "全天": pd.Series(True, index=df.index),
        "尖峰": is_peak(df),
    }
    if "district" in df.columns:
        out["大安區"] = df["district"] == "大安區"
        out["校區"] = df["district"] == "臺大公館校區"

    # 順便提供平日／放假日拆解（用 calendar_tw，連國定假日也能正確歸類）
    if "src_time" in df.columns and len(df) > 0:
        target_dates = (
            pd.to_datetime(df["src_time"], utc=True) + pd.Timedelta(minutes=30)
        ).dt.tz_convert("Asia/Taipei").dt.date
        off = target_dates.map(is_offday)
        out["平日"] = ~off
        out["放假日"] = off

    return out


def _active_subsets(df, subsets):
    """過濾掉沒有樣本的空子集合，避免空表造成指標計算錯誤。"""
    subs = online_subsets(df) if subsets is None else subsets
    active = {}
    for name, mask in subs.items():
        if isinstance(mask, slice):
            if len(df) > 0:
                active[name] = mask
        else:
            m = pd.Series(mask, index=df.index, dtype=bool)
            if m.any():
                active[name] = m
    return active


def online_scorecard(df, target_col="y", min_precisions=MIN_PRECISIONS, subsets=None):
    """
    上線模型的排序成績單（跟 Baseline ①「維持現狀」並列）。

    參數：
        df              load_outcomes() 的結果（需已配對好答案，不含缺值）
        target_col      要評哪個答案欄位：預設 "y"（<= 1 台）；可傳 "y_le0"（<= 0 台輔助指標）
        min_precisions  固定精確率門檻清單（預設 P60 / P70 / P80）
        subsets         自訂子集合 dict；None 則用 online_subsets(df)

    回傳 DataFrame（欄位：時段、模型、樣本數、base rate、PR-AUC、recall@P60/70/80）。
    """
    if df.empty:
        return pd.DataFrame(columns=["時段", "模型", "樣本數", "base rate", "PR-AUC"]
                            + ["recall@P{:.0f}".format(p * 100) for p in min_precisions])

    # evaluate.scorecard() 固定讀 part["y"]；如果要評輔助指標 y_le0，先暫時把該欄放到 "y"
    part = df if target_col == "y" else df.assign(y=df[target_col])
    active = _active_subsets(part, subsets)

    scores = {
        "① 維持現狀": persistence_score(part),
        "② 上線模型": part["prob"].astype(float),
    }
    rows = scorecard(part, scores, active, min_precisions=min_precisions)
    return pd.DataFrame(rows)


def alert_scorecard(df, threshold=1, subsets=None):
    """
    評估網頁上「實際亮燈警告（alert == True）」的真實精確率與召回率，
    同時對照最直覺的做法「直接照抄現在（bikes_available <= threshold）」。

    回傳 DataFrame，每個子集合兩列：
      - 直接照抄現在（bikes <= 1）
      - 上線亮燈（alert = True）
    """
    cols = [
        "時段", "做法", "樣本數", "base rate",
        "亮燈次數", "亮燈率", "實際精確率", "實際召回率",
        "TP", "FP", "FN",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    active = _active_subsets(df, subsets)
    rows = []

    for sub_name, mask in active.items():
        y = df["y"][mask].to_numpy(dtype=bool)
        base_rate = float(y.mean())

        decisions = (
            ("直接照抄現在 (<= {})".format(threshold),
             (df["bikes_available"][mask] <= threshold).to_numpy(dtype=bool)),
            ("上線亮燈 (alert)",
             df["alert"][mask].to_numpy(dtype=bool)),
        )
        for method, pred in decisions:
            prec, rec = precision_recall_at(y, pred)
            tp = int((y & pred).sum())
            fp = int((~y & pred).sum())
            fn = int((y & ~pred).sum())
            rows.append({
                "時段": sub_name,
                "做法": method,
                "樣本數": len(y),
                "base rate": base_rate,
                "亮燈次數": int(pred.sum()),
                "亮燈率": float(pred.mean()),
                "實際精確率": prec,
                "實際召回率": rec,
                "TP": tp,
                "FP": fp,
                "FN": fn,
            })

    return pd.DataFrame(rows, columns=cols)


def daily_scorecard(df, min_precision=0.7):
    """
    逐日上線成績單 —— 用來看每天的表現有沒有劇烈波動或隨時間衰退。

    以預測當下的台北日期（date）分組，每天計算：
      - 樣本數、實際發生率（<= 1）
      - 維持現狀 PR-AUC、上線模型 PR-AUC、兩者差距
      - recall@P70（或指定的 min_precision）
      - 實際亮燈率、實際亮燈精確率、實際亮燈召回率
      - 當日使用的模型版本
    """
    rec_col = "recall@P{:.0f}".format(min_precision * 100)
    cols = [
        "日期", "星期", "樣本數", "發生率",
        "維持現狀 PR-AUC", "模型 PR-AUC", "PR-AUC 領先",
        rec_col, "亮燈率", "亮燈精確率", "亮燈召回率", "模型版本",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for date_str, g in df.groupby("date", sort=True):
        d = pd.Timestamp(date_str).date()
        wd = WEEKDAY_ZH[d.weekday()]
        wd_label = wd + ("(休)" if is_offday(d) else "")

        y = g["y"].to_numpy(dtype=bool)
        s_pers = persistence_score(g).to_numpy(dtype=float)
        s_model = g["prob"].to_numpy(dtype=float)
        alert = g["alert"].to_numpy(dtype=bool)

        ap_pers = average_precision(y, s_pers)
        ap_model = average_precision(y, s_model)
        rec_p = recall_at_precision(y, s_model, min_precision=min_precision)
        al_prec, al_rec = precision_recall_at(y, alert)
        vers = ",".join(sorted(g["model_version"].dropna().astype(str).unique()))

        rows.append({
            "日期": date_str,
            "星期": wd_label,
            "樣本數": len(y),
            "發生率": float(y.mean()),
            "維持現狀 PR-AUC": ap_pers,
            "模型 PR-AUC": ap_model,
            "PR-AUC 領先": ap_model - ap_pers,
            rec_col: rec_p,
            "亮燈率": float(alert.mean()),
            "亮燈精確率": al_prec,
            "亮燈召回率": al_rec,
            "模型版本": vers,
        })

    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# phase 5-3：機率校正檢查（模型說「70% 會沒車」，實際上是不是真的約 7 成？）
# ---------------------------------------------------------------------------

def calibration_table(df, n_bins=10):
    """
    把預測機率分成 n_bins 個等寬區間（預設每 10% 一格），
    比較每一格的「平均預測機率」和「實際借不到車比例」。

    為什麼要做這張表？
    網頁直接把 prob 顯示成百分比（例如「72%」）。如果模型說 70% 的站
    實際上只有 40% 沒車，使用者很快就會不信任這個數字。

    回傳 DataFrame（只保留有樣本的區間）：
        區間          例如 "[0.0, 0.1)"、最後一格 "[0.9, 1.0]"
        樣本數        落在這個機率區間的筆數
        佔比          佔全部樣本的比例
        平均預測機率  這一格裡模型預測機率的平均
        實際發生率    這一格裡真的發生借不到車（y=True）的比例
        偏差          平均預測機率 − 實際發生率
                      （正值 = 模型太悲觀／高估風險；負值 = 模型太樂觀／低估風險）
    """
    cols = ["區間", "樣本數", "佔比", "平均預測機率", "實際發生率", "偏差"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    prob = df["prob"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    n_total = len(prob)

    # 用 searchsorted 切分：[edges[k], edges[k+1])，最後一格含 1.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.searchsorted(edges[1:-1], prob, side="right")

    rows = []
    for k in range(n_bins):
        mask = bin_idx == k
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        lo, hi = edges[k], edges[k + 1]
        right_bracket = "]" if k == n_bins - 1 else ")"
        label = "[{:.0f}%, {:.0f}%{}".format(lo * 100, hi * 100, right_bracket)
        pred_mean = float(prob[mask].mean())
        actual_rate = float(y[mask].mean())
        rows.append({
            "區間": label,
            "樣本數": cnt,
            "佔比": cnt / n_total,
            "平均預測機率": pred_mean,
            "實際發生率": actual_rate,
            "偏差": pred_mean - actual_rate,
        })
    return pd.DataFrame(rows, columns=cols)


def calibration_metrics(y_true, prob, n_bins=10):
    """
    計算一組預測的機率校正總結指標：

      - 平均預測機率 / 實際發生率 / 整體偏差（預測 − 實際）：看整體有沒有系統性高估或低估
      - ECE（Expected Calibration Error）：各機率區間 |預測 − 實際| 的加權平均（越小越準，0 = 完美）
      - Brier Score：mean((prob - y)^2)，越小越好（0 = 完美）
      - Brier Skill Score：1 - Brier / Brier_ref，其中 Brier_ref = base_rate * (1 - base_rate)
        是「永遠只猜平均發生率」的 Brier Score。> 0 代表贏過只猜平均，越接近 1 越好。
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    n = len(y)
    if n == 0:
        return {
            "平均預測機率": float("nan"),
            "實際發生率": float("nan"),
            "整體偏差": float("nan"),
            "ECE": float("nan"),
            "Brier": float("nan"),
            "Brier Skill": float("nan"),
        }

    pred_mean = float(p.mean())
    base_rate = float(y.mean())

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.searchsorted(edges[1:-1], p, side="right")
    ece = 0.0
    for k in range(n_bins):
        mask = bin_idx == k
        cnt = int(mask.sum())
        if cnt:
            ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))

    brier = float(np.mean((p - y) ** 2))
    brier_ref = base_rate * (1.0 - base_rate)
    bss = (1.0 - brier / brier_ref) if brier_ref > 0 else 0.0

    return {
        "平均預測機率": pred_mean,
        "實際發生率": base_rate,
        "整體偏差": pred_mean - base_rate,
        "ECE": float(ece),
        "Brier": brier,
        "Brier Skill": float(bss),
    }


def calibration_summary(df, n_bins=10, subsets=None):
    """各切面（全天／尖峰／大安區／校區／平日／放假日）的機率校正總結表。"""
    cols = ["時段", "樣本數", "平均預測機率", "實際發生率", "整體偏差", "ECE", "Brier", "Brier Skill"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    active = _active_subsets(df, subsets)
    rows = []
    for sub_name, mask in active.items():
        y = df["y"][mask].to_numpy(dtype=float)
        p = df["prob"][mask].to_numpy(dtype=float)
        m = calibration_metrics(y, p, n_bins=n_bins)
        rows.append({"時段": sub_name, "樣本數": len(y), **m})
    return pd.DataFrame(rows, columns=cols)


def website_tier_table(df, mid_prob=MID_RISK_PROB):
    """
    對照網頁（site/app.js）的三級燈號，檢查每一級實際有多容易借不到車：
      - 綠燈「應該借得到」：未亮警告 且 prob < 20%
      - 黃燈「可能借不到」：未亮警告 且 prob >= 20%
      - 紅燈「很可能借不到」：alert == True（prob >= 警告門檻）

    直接用 alert 欄位判斷紅燈，就算之後重訓換了新門檻，也能精準對應當時網頁真的亮什麼燈。
    """
    cols = ["網頁燈號", "樣本數", "佔比", "平均預測機率", "實際發生率", "偏差"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    alert = df["alert"].to_numpy(dtype=bool)
    prob = df["prob"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    n_total = len(df)

    tiers = (
        ("綠燈：應該借得到 (< {:.0f}%)".format(mid_prob * 100), (~alert) & (prob < mid_prob)),
        ("黃燈：可能借不到 ({:.0f}% ~ 門檻)".format(mid_prob * 100), (~alert) & (prob >= mid_prob)),
        ("紅燈：很可能借不到 (alert)", alert),
    )

    rows = []
    for label, mask in tiers:
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append({
                "網頁燈號": label, "樣本數": 0, "佔比": 0.0,
                "平均預測機率": float("nan"), "實際發生率": float("nan"), "偏差": float("nan"),
            })
            continue
        pm = float(prob[mask].mean())
        ar = float(y[mask].mean())
        rows.append({
            "網頁燈號": label,
            "樣本數": cnt,
            "佔比": cnt / n_total,
            "平均預測機率": pm,
            "實際發生率": ar,
            "偏差": pm - ar,
        })
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# phase 5-3：模型衰退與分布漂移檢查（隨時間推移有沒有越來越不準？）
# ---------------------------------------------------------------------------

def daily_drift(df, n_bins=10, min_precision=0.7):
    """
    逐日同時追蹤「排序表現 + 校正誤差 + 發生率」，觀察模型隨上線天數增加是否衰退。

    day_num 是距離上線第一天的天數（從 1 開始），is_offday 方便後續只拿平日比平日，
    避免週日天生發生率低干擾衰退趨勢判斷。
    """
    cols = [
        "日期", "星期", "上線第幾天", "is_offday", "樣本數",
        "實際發生率", "平均預測機率", "整體偏差", "ECE", "Brier",
        "維持現狀 PR-AUC", "模型 PR-AUC", "PR-AUC 領先",
        "recall@P{:.0f}".format(min_precision * 100), "亮燈精確率", "亮燈召回率",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    first_date = pd.Timestamp(df["date"].min())
    rec_col = "recall@P{:.0f}".format(min_precision * 100)
    rows = []

    for date_str, g in df.groupby("date", sort=True):
        ts = pd.Timestamp(date_str)
        d = ts.date()
        off = is_offday(d)
        wd = WEEKDAY_ZH[d.weekday()] + ("(休)" if off else "")
        day_num = int((ts - first_date).days) + 1

        y = g["y"].to_numpy(dtype=bool)
        s_pers = persistence_score(g).to_numpy(dtype=float)
        p = g["prob"].to_numpy(dtype=float)
        alert = g["alert"].to_numpy(dtype=bool)

        cm = calibration_metrics(y, p, n_bins=n_bins)
        ap_pers = average_precision(y, s_pers)
        ap_model = average_precision(y, p)
        rec_p = recall_at_precision(y, p, min_precision=min_precision)
        al_prec, al_rec = precision_recall_at(y, alert)

        rows.append({
            "日期": date_str,
            "星期": wd,
            "上線第幾天": day_num,
            "is_offday": bool(off),
            "樣本數": len(y),
            "實際發生率": cm["實際發生率"],
            "平均預測機率": cm["平均預測機率"],
            "整體偏差": cm["整體偏差"],
            "ECE": cm["ECE"],
            "Brier": cm["Brier"],
            "維持現狀 PR-AUC": ap_pers,
            "模型 PR-AUC": ap_model,
            "PR-AUC 領先": ap_model - ap_pers,
            rec_col: rec_p,
            "亮燈精確率": al_prec,
            "亮燈召回率": al_rec,
        })

    return pd.DataFrame(rows, columns=cols)


def weekly_drift(df, weekdays_only=False, n_bins=10, min_precision=0.7):
    """
    把上線期間每 7 天切一週（第 1 週、第 2 週…），對比各週的表現與校正。

    weekdays_only=True 時只保留平日（週一～週五非國定假日）：
      這是最公平的衰退比較方式 —— 兩週都是完整的週一到週五，
      不會因為週末天數不同或週日發生率偏低而誤判模型變差。
    """
    rec_col = "recall@P{:.0f}".format(min_precision * 100)
    cols = [
        "週次", "日期範圍", "天數", "樣本數",
        "實際發生率", "平均預測機率", "整體偏差", "ECE", "Brier",
        "維持現狀 PR-AUC", "模型 PR-AUC", "PR-AUC 領先",
        rec_col, "亮燈精確率", "亮燈召回率",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    work = df.copy()
    dates = pd.to_datetime(work["date"])
    first_date = dates.min()
    work["_week"] = ((dates - first_date).dt.days // 7) + 1

    if weekdays_only:
        off_map = {d: is_offday(pd.Timestamp(d).date()) for d in work["date"].unique()}
        work = work[~work["date"].map(off_map)]
        if work.empty:
            return pd.DataFrame(columns=cols)

    rows = []
    for wk, g in work.groupby("_week", sort=True):
        y = g["y"].to_numpy(dtype=bool)
        s_pers = persistence_score(g).to_numpy(dtype=float)
        p = g["prob"].to_numpy(dtype=float)
        alert = g["alert"].to_numpy(dtype=bool)

        cm = calibration_metrics(y, p, n_bins=n_bins)
        ap_pers = average_precision(y, s_pers)
        ap_model = average_precision(y, p)
        rec_p = recall_at_precision(y, p, min_precision=min_precision)
        al_prec, al_rec = precision_recall_at(y, alert)

        label = "第 {} 週{}".format(int(wk), "（平日）" if weekdays_only else "")
        rows.append({
            "週次": label,
            "日期範圍": "{} ~ {}".format(g["date"].min(), g["date"].max()),
            "天數": int(g["date"].nunique()),
            "樣本數": len(y),
            "實際發生率": cm["實際發生率"],
            "平均預測機率": cm["平均預測機率"],
            "整體偏差": cm["整體偏差"],
            "ECE": cm["ECE"],
            "Brier": cm["Brier"],
            "維持現狀 PR-AUC": ap_pers,
            "模型 PR-AUC": ap_model,
            "PR-AUC 領先": ap_model - ap_pers,
            rec_col: rec_p,
            "亮燈精確率": al_prec,
            "亮燈召回率": al_rec,
        })

    return pd.DataFrame(rows, columns=cols)


def drift_slope(daily_df, metric, weekdays_only=True):
    """
    計算某個指標「每過 7 天（每週）」的線性變化斜率（最小平方法 OLS）。

    回傳 float（例如 -0.005 代表每過一週該指標約降 0.005）；
    若有效天數不足 2 天或天數沒有變化，回傳 None。
    """
    if daily_df.empty:
        return None
    sub = daily_df[~daily_df["is_offday"].astype(bool)] if weekdays_only else daily_df
    sub = sub.dropna(subset=["上線第幾天", metric])
    if len(sub) < 2:
        return None
    x = sub["上線第幾天"].to_numpy(dtype=float)
    y = sub[metric].to_numpy(dtype=float)
    var_x = float(np.sum((x - x.mean()) ** 2))
    if var_x == 0.0:
        return None
    slope_per_day = float(np.sum((x - x.mean()) * (y - y.mean())) / var_x)
    return slope_per_day * 7.0
