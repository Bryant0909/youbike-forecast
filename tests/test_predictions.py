"""
phase 5-1：上線預測紀錄讀取與對答案（src/youbike/predictions.py）的測試。

驗證重點：
  1. 配對規則（±2.5 分鐘找最近快照、超出門檻不亂配、精確邊界與最近鄰挑選）
  2. 跟 dataset.make_labels() 的結果逐列完全一致（線上對答案與離線訓練同一把尺）
  3. 跨午夜自動多讀隔天快照（23:45 的預測對得到隔天 00:15 的答案）
  4. 未對到答案的處理：drop_unmatched=True/False、尾端未滿 30 分鐘 vs 中間空洞拆解
  5. 停用中站點（is_active == 0）不算有效答案
  6. 實務防呆：日檔 + 小檔同時存在去重、ms/ns 時間精度混用、model_version 篩選、
     空表保護、找不到 predictions/ 報 DataNotFound
  7. 與既有評估工具（evaluate.is_peak、baselines.persistence_score）可直接銜接
"""

import os

import pandas as pd
import pytest

from youbike.baselines import persistence_score
from youbike.data import DataNotFound
from youbike.dataset import make_labels
from youbike.evaluate import is_peak
from youbike.predictions import load_outcomes, load_predictions, match_outcomes


def _ts(iso_str):
    """把台北時間字串轉成 UTC Timestamp（毫秒精度，跟真實 Parquet 一樣）。"""
    return pd.Timestamp(iso_str, tz="Asia/Taipei").tz_convert("UTC").as_unit("ms")


def _make_pred_row(station_id, taipei_time, bikes=5, prob=0.3, alert=False,
                   version="2026-11-21", lag_sec=90):
    t = _ts(taipei_time)
    return {
        "station_id": station_id,
        "src_time": t,
        "bikes_available": bikes,
        "prob": prob,
        "alert": alert,
        "model_version": version,
        "predicted_at": (t + pd.Timedelta(seconds=lag_sec)).as_unit("ms"),
    }


def _make_snap_row(station_id, taipei_time, bikes=5, is_active=1):
    t = _ts(taipei_time)
    return {
        "station_id": station_id,
        "is_active": is_active,
        "total_docks": 20,
        "bikes_available": bikes,
        "docks_available": 20 - bikes,
        "src_time": t,
        "fetched_at": (t + pd.Timedelta(seconds=60)).as_unit("ms"),
    }


def _write_fake_repo(root, snaps_by_day, preds_by_day, stations=None):
    """在暫存目錄建立跟 data-branch/ 相同結構的測試資料夾。"""
    os.makedirs(os.path.join(root, "snapshots"), exist_ok=True)
    os.makedirs(os.path.join(root, "predictions"), exist_ok=True)

    if stations is None:
        stations = pd.DataFrame([
            {"station_id": "S1", "name": "YouBike2.0_大安站", "district": "大安區",
             "address": "信義路", "lat": 25.033, "lon": 121.543},
            {"station_id": "S2", "name": "YouBike2.0_小小福", "district": "臺大公館校區",
             "address": "羅斯福路", "lat": 25.017, "lon": 121.539},
        ])
    stations.to_parquet(os.path.join(root, "stations.parquet"), index=False)

    for day, df in snaps_by_day.items():
        df.to_parquet(os.path.join(root, "snapshots", day + ".parquet"), index=False)

    for day, spec in preds_by_day.items():
        # spec 可以是 DataFrame（存成日檔）或 list of (檔名, DataFrame)（存成小檔資料夾）
        if isinstance(spec, pd.DataFrame):
            spec.to_parquet(os.path.join(root, "predictions", day + ".parquet"), index=False)
        else:
            d = os.path.join(root, "predictions", day)
            os.makedirs(d, exist_ok=True)
            for fname, part in spec:
                part.to_parquet(os.path.join(d, fname), index=False)


# ---------------------------------------------------------------------------
# 1. 配對規則：±2.5 分鐘容忍度、最近鄰、邊界與 y / y_le0
# ---------------------------------------------------------------------------

def test_match_tolerance_nearest_and_labels():
    # 各測試案例間隔 10 分鐘，避免相鄰案例的快照互相干擾
    preds = pd.DataFrame([
        # 正好對到 +30m（0 台 -> y=True, y_le0=True）
        _make_pred_row("S1", "2026-11-22 10:00:00", bikes=3, prob=0.8, alert=True),
        # 容忍範圍內 +32m（1 台 -> y=True, y_le0=False）
        _make_pred_row("S1", "2026-11-22 10:10:00", bikes=4, prob=0.5, alert=True),
        # 兩個都在容忍範圍內：+28.5m(-90s) 與 +31m(+60s) -> 應挑較近的 +31m
        _make_pred_row("S1", "2026-11-22 10:20:00", bikes=5, prob=0.2, alert=False),
        # 剛好在邊界 +27.5m(-150s) -> 應對得到
        _make_pred_row("S1", "2026-11-22 10:30:00", bikes=5, prob=0.2, alert=False),
        # 超出容忍範圍：最近的是 +27m(-180s) 和 +33m(+180s) -> 應對不到
        _make_pred_row("S1", "2026-11-22 10:40:00", bikes=5, prob=0.2, alert=False),
    ])

    snaps = pd.DataFrame([
        _make_snap_row("S1", "2026-11-22 10:30:00", bikes=0),   # 給 10:00 (0s)
        _make_snap_row("S1", "2026-11-22 10:42:00", bikes=1),   # 給 10:10 (+120s)
        _make_snap_row("S1", "2026-11-22 10:48:30", bikes=9),   # 給 10:20 (-90s)
        _make_snap_row("S1", "2026-11-22 10:51:00", bikes=2),   # 給 10:20 (+60s，更近!)
        _make_snap_row("S1", "2026-11-22 10:57:30", bikes=7),   # 給 10:30 (-150s，剛好邊界)
        _make_snap_row("S1", "2026-11-22 11:07:00", bikes=4),   # 給 10:40 (-180s，超出)
        _make_snap_row("S1", "2026-11-22 11:13:00", bikes=4),   # 給 10:40 (+180s，超出)
    ])

    # drop_unmatched=True：應該留 4 筆（10:40 被跳過）
    matched = match_outcomes(preds, snaps, threshold=1, drop_unmatched=True, verbose=False)
    assert len(matched) == 4
    assert list(matched["bikes_future"]) == [0, 1, 2, 7]
    assert list(matched["y"]) == [True, True, False, False]
    assert list(matched["y_le0"]) == [True, False, False, False]
    assert list(matched["label_gap_sec"]) == [0.0, 120.0, 60.0, -150.0]

    # drop_unmatched=False：應保留全部 5 筆，10:40 那筆答案欄位全是缺失值
    kept = match_outcomes(preds, snaps, threshold=1, drop_unmatched=False, verbose=False)
    assert len(kept) == 5
    miss = kept[kept["src_time"] == _ts("2026-11-22 10:40:00")].iloc[0]
    assert pd.isna(miss["label_time"])
    assert pd.isna(miss["bikes_future"])
    assert pd.isna(miss["y"])
    assert pd.isna(miss["y_le0"])


# ---------------------------------------------------------------------------
# 2. 跟 dataset.make_labels() 逐列完全一致
# ---------------------------------------------------------------------------

def test_exact_equivalence_with_make_labels():
    """同一批快照，match_outcomes() 算出的答案必須跟離線訓練的 make_labels() 完全一樣。"""
    times = pd.date_range("2026-11-22 08:00", periods=30, freq="5min", tz="Asia/Taipei")
    # 刻意挖掉中間幾筆模擬缺漏
    times = [t for i, t in enumerate(times) if i not in (10, 11, 12)]

    snap_rows, pred_rows = [], []
    for i, t in enumerate(times):
        t_str = t.strftime("%Y-%m-%d %H:%M:%S")
        for s_idx, sid in enumerate(["S1", "S2"]):
            bikes = (i + s_idx * 2) % 4   # 涵蓋 0, 1, 2, 3 台
            snap_rows.append(_make_snap_row(sid, t_str, bikes=bikes))
            pred_rows.append(_make_pred_row(sid, t_str, bikes=bikes, prob=0.25 * (3 - bikes)))

    snaps = pd.DataFrame(snap_rows)
    preds = pd.DataFrame(pred_rows)

    offline = make_labels(snaps, threshold=1, verbose=False)
    online = match_outcomes(preds, snaps, threshold=1, drop_unmatched=True, verbose=False)

    cols = [
        "station_id", "src_time", "label_time", "bikes_future", "y",
        "target_hour", "target_minute", "target_weekday", "target_is_weekend",
    ]
    pd.testing.assert_frame_equal(
        online[cols].reset_index(drop=True),
        offline[cols].reset_index(drop=True),
        check_dtype=False,
    )


# ---------------------------------------------------------------------------
# 3. 跨午夜自動多讀隔天快照 + 停用站點過濾 + 小檔與日檔混合去重
# ---------------------------------------------------------------------------

def test_load_outcomes_cross_midnight_and_dedup(tmp_path):
    root = str(tmp_path)

    # 11/22 23:45 的預測，答案落在 11/23 00:15
    # S2 在 11/23 00:15 變成 is_active=0（維修停用），應該對不到有效答案
    p_1122_day = pd.DataFrame([
        _make_pred_row("S1", "2026-11-22 23:45:00", bikes=3, prob=0.7, alert=True),
        _make_pred_row("S2", "2026-11-22 23:45:00", bikes=2, prob=0.6, alert=True),
    ])
    # 刻意再放一個同一天的重複小檔，確認日檔 + 小檔並存時不會重複計數
    p_1122_dup = pd.DataFrame([
        _make_pred_row("S1", "2026-11-22 23:45:00", bikes=3, prob=0.7, alert=True),
    ])

    s_1122 = pd.DataFrame([
        _make_snap_row("S1", "2026-11-22 23:45:00", bikes=3, is_active=1),
        _make_snap_row("S2", "2026-11-22 23:45:00", bikes=2, is_active=1),
    ])
    s_1123 = pd.DataFrame([
        _make_snap_row("S1", "2026-11-23 00:15:00", bikes=1, is_active=1),
        _make_snap_row("S2", "2026-11-23 00:15:00", bikes=0, is_active=0),  # 停用！
    ])

    # 先放日檔 + 同日期小檔，以及一個 latest.json（應被忽略）
    _write_fake_repo(
        root,
        snaps_by_day={"2026-11-22": s_1122, "2026-11-23": s_1123},
        preds_by_day={"2026-11-22": p_1122_day},
    )
    small_dir = os.path.join(root, "predictions", "2026-11-22")
    os.makedirs(small_dir, exist_ok=True)
    p_1122_dup.to_parquet(os.path.join(small_dir, "20261122T234500.parquet"), index=False)
    with open(os.path.join(root, "predictions", "latest.json"), "w", encoding="utf-8") as f:
        f.write("{}")

    # 只要求 end="2026-11-22"，仍應自動讀 11/23 的快照來對 23:45 的答案
    out = load_outcomes(start="2026-11-22", end="2026-11-22",
                        data_dir=root, with_station_info=True, verbose=False)

    assert len(out) == 1
    row = out.iloc[0]
    assert row["station_id"] == "S1"
    assert row["district"] == "大安區"
    assert row["bikes_future"] == 1
    assert bool(row["y"]) is True
    assert bool(row["y_le0"]) is False
    assert row["target_hour"] == 0
    assert row["target_minute"] == 15
    assert row["predict_lag_sec"] == 90

    # 確認可以直接接既有的 evaluate.is_peak 與 baselines.persistence_score
    assert list(is_peak(out)) == [False]
    assert list(persistence_score(out)) == [-3.0]


# ---------------------------------------------------------------------------
# 4. 邊界防呆：不同時間精度、尾端 vs 空洞拆解、模型版本篩選、缺目錄
# ---------------------------------------------------------------------------

def test_mixed_timestamp_units_and_unmatched_breakdown(capsys):
    preds = pd.DataFrame([
        _make_pred_row("S1", "2026-11-22 08:00:00", bikes=5),   # 對得到 08:30
        _make_pred_row("S1", "2026-11-22 08:05:00", bikes=5),   # 中間空洞（08:35 沒快照）
        _make_pred_row("S1", "2026-11-22 08:40:00", bikes=5),   # 尾端未滿 30 分鐘（最新快照在 08:40）
    ])
    # 刻意把 snapshots 的時間轉成奈秒（ns），確認跟毫秒（ms）混用不會報錯
    snaps = pd.DataFrame([
        _make_snap_row("S1", "2026-11-22 08:30:00", bikes=0),
        _make_snap_row("S1", "2026-11-22 08:40:00", bikes=3),
    ])
    snaps["src_time"] = snaps["src_time"].dt.as_unit("ns")

    out = match_outcomes(preds, snaps, verbose=True)
    captured = capsys.readouterr().out
    assert len(out) == 1
    assert "尾端未滿 30 分鐘：1" in captured
    assert "中間空洞／停用：1" in captured


def test_empty_inputs_and_missing_dir(tmp_path):
    # 沒有 predictions/ 資料夾 -> 報 DataNotFound
    os.makedirs(os.path.join(str(tmp_path), "snapshots"), exist_ok=True)
    with pytest.raises(DataNotFound):
        load_predictions(data_dir=str(tmp_path))

    # 空的 predictions / 空的 snapshots 都不會當掉
    empty_preds = pd.DataFrame(columns=[
        "station_id", "src_time", "bikes_available", "prob", "alert",
        "model_version", "predicted_at",
    ])
    empty_snaps = pd.DataFrame(columns=["station_id", "src_time", "bikes_available"])
    res_empty = match_outcomes(empty_preds, empty_snaps, verbose=False)
    assert res_empty.empty
    assert {"label_time", "bikes_future", "y", "y_le0", "target_hour"}.issubset(res_empty.columns)

    one_pred = pd.DataFrame([_make_pred_row("S1", "2026-11-22 09:00:00")])
    res_no_snap = match_outcomes(one_pred, empty_snaps, drop_unmatched=False, verbose=False)
    assert len(res_no_snap) == 1
    assert pd.isna(res_no_snap.iloc[0]["bikes_future"])


def test_model_version_filter(tmp_path):
    root = str(tmp_path)
    preds = pd.DataFrame([
        _make_pred_row("S1", "2026-11-22 09:00:00", version="2026-11-21"),
        _make_pred_row("S2", "2026-11-22 09:00:00", version="2026-12-21"),
    ])
    snaps = pd.DataFrame([
        _make_snap_row("S1", "2026-11-22 09:30:00", bikes=1),
        _make_snap_row("S2", "2026-11-22 09:30:00", bikes=5),
    ])
    _write_fake_repo(root, {"2026-11-22": snaps}, {"2026-11-22": preds})

    v1 = load_predictions(model_version="2026-11-21", data_dir=root, verbose=False)
    assert list(v1["station_id"]) == ["S1"]

    with pytest.raises(DataNotFound):
        load_predictions(model_version="no-such-version", data_dir=root, verbose=False)
