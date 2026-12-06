"""
phase 6-3：借出速率、預估歸零時間與新站冷啟動貝氏平滑的單元測試。

驗證重點：
  1. drain_rate_15m、est_min_to_low、est_bikes_30m_linear、accel_5_15 手算驗證
     （含現在 <= 1 台給 0 分鐘、沒在流失給上限 240 分鐘、缺 lag 時保持 NaN）
  2. 新站冷啟動（0 天歷史）時，low_rate_slot_smooth 自動退回同區同時段先驗（不是 NaN）
  3. 只有 1 天歷史時，low_rate_slot_smooth 正確往同區先驗拉回（手算公式驗證）
"""

import numpy as np
import pandas as pd
import pytest

from youbike.features import (
    COLDSTART_PRIOR_N,
    MAX_EST_MIN_TO_LOW,
    daily_low_counts,
    profile_features,
    station_features,
)


def _ts(s):
    return pd.Timestamp(s, tz="Asia/Taipei").tz_convert("UTC").as_unit("ms")


def test_dynamics_features_by_hand():
    # 造一條單站時間線：08:00(40台) -> 08:05(34台) -> 08:10(26台) -> 08:15(16台)
    # 在 08:15：bikes=16, lag5=26(diff5=-10), lag15=40(diff15=-24)
    #   drain_rate_15m = 24 / 15 = 1.6 台/分
    #   est_min_to_low = (16 - 1) / 1.6 = 9.375 分鐘
    #   est_bikes_30m_linear = 16 + 2 * (-24) = -32
    #   accel_5_15 = (-10/5) - (-24/15) = -2.0 - (-1.6) = -0.4 台/分
    rows = []
    for hm, b in [
        ("08:00:00", 40),
        ("08:05:00", 34),
        ("08:10:00", 26),
        ("08:15:00", 16),
        ("08:20:00", 18),   # 08:20: lag15=34 -> diff15=-16；再造一筆還車
        ("08:25:00", 28),
        ("08:30:00", 30),   # 08:30: lag15=16 -> diff15=+14（增加中 -> est_min_to_low=240）
        ("08:35:00", 1),    # 08:35: bikes=1 -> est_min_to_low=0.0
    ]:
        t = _ts("2026-11-25 " + hm)
        rows.append({
            "station_id": "S1", "src_time": t, "fetched_at": t,
            "bikes_available": b, "total_docks": 50, "docks_available": 50 - b, "is_active": 1,
        })
    h = pd.DataFrame(rows)
    sf = station_features(h).reset_index(drop=True)

    # 08:00 沒有 15 分鐘前 -> 全部是 NaN
    assert pd.isna(sf.loc[0, "drain_rate_15m"])
    assert pd.isna(sf.loc[0, "est_min_to_low"])
    assert pd.isna(sf.loc[0, "est_bikes_30m_linear"])
    assert pd.isna(sf.loc[0, "accel_5_15"])

    # 08:15（索引 3）手算核對
    r3 = sf.loc[3]
    assert r3["drain_rate_15m"] == pytest.approx(1.6, rel=1e-5)
    assert r3["est_min_to_low"] == pytest.approx(9.375, rel=1e-5)
    assert r3["est_bikes_30m_linear"] == pytest.approx(-32.0, rel=1e-5)
    assert r3["accel_5_15"] == pytest.approx(-0.4, rel=1e-5)

    # 08:30（索引 6，車數在增加 diff15=+14）-> est_min_to_low 給上限 240
    assert sf.loc[6, "est_min_to_low"] == pytest.approx(MAX_EST_MIN_TO_LOW)

    # 08:35（索引 7，現在已經 1 台）-> est_min_to_low 一定是 0
    assert sf.loc[7, "est_min_to_low"] == pytest.approx(0.0)


def test_coldstart_bayesian_smoothing_by_hand():
    # S_old 在大安區有 11/23~11/24 兩天 09:00 的資料（共 20 筆，其中 4 筆 <= 1 -> 先驗 = 0.20）
    # S_new 在大安區 11/25 第一天上線（0 天歷史），11/26 第二天（只有 11/25 一天 10 筆全 <= 1）
    stations = pd.DataFrame([
        {"station_id": "S_old", "district": "大安區", "lat": 25.02, "lon": 121.54},
        {"station_id": "S_new", "district": "大安區", "lat": 25.021, "lon": 121.54},
    ])
    daily = pd.DataFrame([
        {"station_id": "S_old", "day": pd.Timestamp("2026-11-23"), "offday": False, "hour": 9, "low": 2, "n": 10},
        {"station_id": "S_old", "day": pd.Timestamp("2026-11-24"), "offday": False, "hour": 9, "low": 2, "n": 10},
        {"station_id": "S_old", "day": pd.Timestamp("2026-11-25"), "offday": False, "hour": 9, "low": 2, "n": 10},
        # S_new 在 11/25 第一天出現，09 點 10 筆全都 <= 1（非常極端！）
        {"station_id": "S_new", "day": pd.Timestamp("2026-11-25"), "offday": False, "hour": 9, "low": 10, "n": 10},
    ])
    daily["hour"] = daily["hour"].astype("int8")

    samples = pd.DataFrame([
        # 11/25 08:40（target_hour = 09）：S_new 還沒任何過去歷史 -> 應退回大安區先驗 4/20 = 0.20
        {"station_id": "S_new", "src_time": _ts("2026-11-25 08:40:00")},
        # 11/26 08:40（target_hour = 09）：
        #   嚴格早於 11/26 的大安區 09 點累積：low = 2+2+2+10 = 16, n = 40 -> prior = 0.40
        #   S_new 自己：low = 10, n = 10 (未平滑 = 1.0)
        #   平滑後 = (10 + 60 * 0.40) / (10 + 60) = 34 / 70
        {"station_id": "S_new", "src_time": _ts("2026-11-26 08:40:00")},
    ])

    prof = profile_features(samples, stations, daily)
    # Day 1：未平滑是 NaN，但平滑後拿到同區先驗 0.20
    assert pd.isna(prof.loc[0, "low_rate_slot"])
    assert prof.loc[0, "low_rate_slot_smooth"] == pytest.approx(0.20, rel=1e-5)

    # Day 2：未平滑是極端的 1.0，平滑後被拉回 34/70 ≈ 0.4857
    assert prof.loc[1, "low_rate_slot"] == pytest.approx(1.0)
    expected_day2 = (10.0 + COLDSTART_PRIOR_N * 0.40) / (10.0 + COLDSTART_PRIOR_N)
    assert prof.loc[1, "low_rate_slot_smooth"] == pytest.approx(expected_day2, rel=1e-5)


def test_ntu_bell_features_by_hand():
    """手算驗證臺大下課鐘響距離（min_to_next_bell）與 30 分鐘內校區鐘響旗標。"""
    from test_features import fake_history, fake_weather
    from youbike.citywide import citywide_totals
    from youbike.features import build_features

    history = fake_history(n_stations=2, days=2)
    weather = fake_weather(days=2)
    stations = pd.DataFrame([
        {"station_id": "S0", "district": "大安區", "lat": 25.020, "lon": 121.540},
        {"station_id": "S1", "district": "臺大公館校區", "lat": 25.021, "lon": 121.540},
    ])

    # 2026-10-01 是週四（上課日）；2026-10-03 是週六（放假日）
    # 下課鐘響含 17:20 (1040m), 21:05 (1265m)
    samples = pd.DataFrame([
        {"station_id": "S1", "src_time": _ts("2026-10-01 17:04:00"), "date": "2026-10-01"},  # 距 17:20 = 16 分 -> True
        {"station_id": "S0", "src_time": _ts("2026-10-01 17:04:00"), "date": "2026-10-01"},  # 大安區 -> bell_in_30m_campus=False
        {"station_id": "S1", "src_time": _ts("2026-10-01 16:35:00"), "date": "2026-10-01"},  # 距 17:20 = 45 分 -> False
        {"station_id": "S1", "src_time": _ts("2026-10-01 21:10:00"), "date": "2026-10-01"},  # 過最後一堂 -> 999, False
        {"station_id": "S1", "src_time": _ts("2026-10-03 17:04:00"), "date": "2026-10-03"},  # 週六放假 -> 999, False
    ])
    samples["src_time"] = samples["src_time"].astype("datetime64[ms, UTC]")
    out = build_features(samples, history, stations=stations,
                         citywide=citywide_totals(history), weather=weather)

    assert out.loc[0, "min_to_next_bell"] == pytest.approx(16.0)
    assert bool(out.loc[0, "bell_in_30m_campus"]) is True

    assert out.loc[1, "min_to_next_bell"] == pytest.approx(16.0)
    assert bool(out.loc[1, "bell_in_30m_campus"]) is False

    assert out.loc[2, "min_to_next_bell"] == pytest.approx(45.0)
    assert bool(out.loc[2, "bell_in_30m_campus"]) is False

    assert out.loc[3, "min_to_next_bell"] == pytest.approx(999.0)
    assert bool(out.loc[3, "bell_in_30m_campus"]) is False

    assert out.loc[4, "min_to_next_bell"] == pytest.approx(999.0)
    assert bool(out.loc[4, "bell_in_30m_campus"]) is False
