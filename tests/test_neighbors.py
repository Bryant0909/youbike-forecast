"""
phase 6-2：空間外溢特徵（src/youbike/neighbors.py）的測試。

驗證重點：
  1. 手算反距離加權平均（nbr_bikes_mean、nbr_fill_ratio、nbr_low_frac、nbr_diff15_mean）
     與最近鄰（nbr_nearest_bikes），確認「自己不算自己的鄰居」
  2. 超出半徑的孤立站回傳 NaN（不亂抓遠方站）
  3. 最近鄰在該時刻停用／缺資料時，自動改取次近的營運中鄰居
  4. 新增一個「只在未來出現的站」不影響過去時刻的鄰近特徵（零洩漏）
"""

import numpy as np
import pandas as pd
import pytest

from youbike.neighbors import NEIGHBOR_FEATURES, _haversine_matrix, neighbor_features


def _t(s):
    return pd.Timestamp(s, tz="Asia/Taipei").tz_convert("UTC").as_unit("ms")


def test_neighbor_features_by_hand():
    # S0 在原點；S1 在正北約 111m；S2 在正北約 222m；S3 在約 1.1km 外（超出 400m 半徑）
    stations = pd.DataFrame([
        {"station_id": "S0", "lat": 25.000, "lon": 121.500},
        {"station_id": "S1", "lat": 25.001, "lon": 121.500},
        {"station_id": "S2", "lat": 25.002, "lon": 121.500},
        {"station_id": "S3", "lat": 25.010, "lon": 121.500},
    ])
    t0 = _t("2026-11-22 10:00:00")
    st_feats = pd.DataFrame([
        {"station_id": "S0", "src_time": t0, "bikes_available": 10, "total_docks": 20, "diff15": 0.0},
        {"station_id": "S1", "src_time": t0, "bikes_available": 1,  "total_docks": 10, "diff15": -4.0},
        {"station_id": "S2", "src_time": t0, "bikes_available": 6,  "total_docks": 20, "diff15": -2.0},
        {"station_id": "S3", "src_time": t0, "bikes_available": 0,  "total_docks": 20, "diff15": -10.0},
    ])
    samples = st_feats[["station_id", "src_time"]].copy()

    nf = neighbor_features(samples, st_feats, stations, radius_m=400.0, smooth_m=50.0)
    assert list(nf.columns) == NEIGHBOR_FEATURES

    # 手算 S0 的鄰居：只有 S1 和 S2（不含 S0 自己，也不含 1.1km 外的 S3）
    dist = _haversine_matrix(stations["lat"], stations["lon"])
    w1 = 1.0 / (dist[0, 1] + 50.0)
    w2 = 1.0 / (dist[0, 2] + 50.0)
    r0 = nf.iloc[0]
    assert r0["nbr_bikes_mean"] == pytest.approx((w1 * 1 + w2 * 6) / (w1 + w2), rel=1e-5)
    assert r0["nbr_low_frac"] == pytest.approx((w1 * 1 + w2 * 0) / (w1 + w2), rel=1e-5)
    assert r0["nbr_fill_ratio"] == pytest.approx((w1 * 1 + w2 * 6) / (w1 * 10 + w2 * 20), rel=1e-5)
    assert r0["nbr_diff15_mean"] == pytest.approx((w1 * (-4) + w2 * (-2)) / (w1 + w2), rel=1e-5)
    assert r0["nbr_nearest_bikes"] == pytest.approx(1.0)   # S1 最近

    # S3 孤立在 1.1km 外 -> 全部鄰近特徵都是 NaN
    r3 = nf.iloc[3]
    assert r3.isna().all()


def test_neighbor_skips_inactive_and_future_station():
    stations = pd.DataFrame([
        {"station_id": "S0", "lat": 25.0000, "lon": 121.500},
        {"station_id": "S1", "lat": 25.0005, "lon": 121.500},  # 最近 (~56m)，但 t0 停用
        {"station_id": "S2", "lat": 25.0015, "lon": 121.500},  # 次近 (~167m)，t0 有營運
    ])
    t0 = _t("2026-11-22 10:00:00")
    t1 = _t("2026-11-22 10:05:00")

    # t0 時 S1 不存在（模擬停用或尚未啟用的未來新站）；t1 時 S1 出現
    st_t0_only = pd.DataFrame([
        {"station_id": "S0", "src_time": t0, "bikes_available": 5, "total_docks": 20, "diff15": 0.0},
        {"station_id": "S2", "src_time": t0, "bikes_available": 8, "total_docks": 20, "diff15": -1.0},
    ])
    st_with_future = pd.concat([
        st_t0_only,
        pd.DataFrame([
            {"station_id": "S0", "src_time": t1, "bikes_available": 5, "total_docks": 20, "diff15": 0.0},
            {"station_id": "S1", "src_time": t1, "bikes_available": 0, "total_docks": 20, "diff15": 0.0},
            {"station_id": "S2", "src_time": t1, "bikes_available": 8, "total_docks": 20, "diff15": -1.0},
        ]),
    ], ignore_index=True)

    s0_t0 = pd.DataFrame([{"station_id": "S0", "src_time": t0}])
    a = neighbor_features(s0_t0, st_t0_only, stations)
    b = neighbor_features(s0_t0, st_with_future, stations)

    # t0 時 S1 沒資料 -> 最近鄰自動退回 S2 (8 台)，且加入 t1 的 S1 不影響 t0
    assert a["nbr_nearest_bikes"].iloc[0] == pytest.approx(8.0)
    pd.testing.assert_frame_equal(a, b)


def test_neighbor_online_equals_offline_non_nan():
    """確保鄰近站在 400m 內（非 NaN）時，線上與離線、刪掉未來前後全部逐列一致。"""
    from test_features import fake_history, fake_weather
    from youbike.citywide import citywide_totals
    from youbike.dataset import make_labels
    from youbike.features import build_features, daily_low_counts
    from youbike.online import latest_features

    history = fake_history(n_stations=3, days=10)
    weather = fake_weather(days=10)
    # 3 站彼此距離約 110m ~ 220m（全在 400m 內，確保所有鄰近特徵都非 NaN）
    close_stations = pd.DataFrame({
        "station_id": ["S0", "S1", "S2"],
        "district": ["大安區", "臺大公館校區", "大安區"],
        "lat": [25.020, 25.021, 25.022],
        "lon": [121.540, 121.540, 121.540],
    })
    samples = make_labels(history, threshold=1, verbose=False)
    full = build_features(samples, history, stations=close_stations,
                          citywide=citywide_totals(history), weather=weather)
    assert full[NEIGHBOR_FEATURES].notna().mean().min() > 0.9

    # 1. 不偷看未來
    cutoff = pd.Timestamp("2026-10-08 18:02", tz="Asia/Taipei")
    early = samples[samples["src_time"] < cutoff].drop(columns=["label_time", "bikes_future", "y"])
    cut = build_features(early, history[history["src_time"] < cutoff], stations=close_stations,
                         citywide=citywide_totals(history[history["src_time"] < cutoff]),
                         weather=weather[weather["fetched_at"] < cutoff])
    key = ["station_id", "src_time"]
    a = full[full["src_time"] < cutoff][key + NEIGHBOR_FEATURES].set_index(key).sort_index()
    b = cut[key + NEIGHBOR_FEATURES].set_index(key).sort_index()
    pd.testing.assert_frame_equal(a, b, check_dtype=False)

    # 2. 線上 == 離線
    t = full["src_time"].iloc[-10]
    day = t.tz_convert("Asia/Taipei").normalize()
    lday = history["src_time"].dt.tz_convert("Asia/Taipei").dt.normalize()
    recent = history[(lday >= day - pd.Timedelta(days=7)) & (history["src_time"] <= t)]
    ctx = history[(lday >= day - pd.Timedelta(days=1)) & (history["src_time"] <= t)]
    past = history[lday < day]
    on = latest_features(recent, close_stations, citywide_totals(ctx),
                         weather, daily_low_counts(past), at=t)
    off_t = full[full["src_time"] == t].set_index("station_id")[NEIGHBOR_FEATURES].sort_index()
    on_t = on.set_index("station_id")[NEIGHBOR_FEATURES].sort_index()
    assert on_t.notna().all().all()
    pd.testing.assert_frame_equal(on_t, off_t, check_dtype=False)
