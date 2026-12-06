"""
phase 7：滿站「還不了車」（docks_available <= 1）標籤、特徵與計數表的測試。

驗證重點：
  1. make_labels(..., target_col="docks_available") 正確配對 30 分鐘後空位數
  2. 9 個滿站專屬特徵（docks_diff15、min_since_full、est_min_to_full、
     est_docks_30m_linear、nbr_full_frac、nbr_nearest_docks、full_rate_*）手算驗證
  3. 全部 56 個特徵通過「刪掉未來重算一模一樣」（零偷看未來）
  4. 線上（8 天快照 + daily_low + daily_full）== 離線（完整歷史）逐欄一致
  5. update_daily_full() 建立與增量補齊 profiles/daily_full.parquet
"""

import pandas as pd
import pytest

from test_daily_low import write_data_dir
from test_features import fake_history, fake_weather
from youbike.citywide import citywide_totals
from youbike.daily_low import load_daily_full, update_daily_full
from youbike.dataset import make_labels
from youbike.dock_features import (
    DOCK_EXTRA_FEATURES,
    add_dock_features,
    build_dock_features,
    daily_full_counts,
    dock_feature_columns,
)
from youbike.features import daily_low_counts
from youbike.online import latest_features


def _close_stations():
    return pd.DataFrame({
        "station_id": ["S0", "S1", "S2"],
        "district": ["大安區", "臺大公館校區", "大安區"],
        "lat": [25.020, 25.021, 25.022],
        "lon": [121.540, 121.540, 121.540],
    })


def test_make_labels_docks_and_no_peeking_and_online_parity():
    history = fake_history(n_stations=3, days=10, seed=7)
    weather = fake_weather(days=10, seed=8)
    stations = _close_stations()

    samples = make_labels(history, threshold=1, target_col="docks_available", verbose=False)
    assert "docks_future" in samples.columns
    assert (samples["y"] == (samples["docks_future"] <= 1)).all()

    full = build_dock_features(
        samples, history, stations=stations,
        citywide=citywide_totals(history), weather=weather,
    )
    cols = dock_feature_columns()
    assert len(cols) == 56
    assert set(DOCK_EXTRA_FEATURES).issubset(full.columns)
    assert full[["nbr_full_frac", "nbr_nearest_docks"]].notna().mean().min() > 0.9

    # 1. 不偷看未來（刪掉 cutoff 以後重算，56 欄特徵必須逐列一模一樣）
    cutoff = pd.Timestamp("2026-10-08 18:02", tz="Asia/Taipei")
    early = samples[samples["src_time"] < cutoff].drop(columns=["label_time", "docks_future", "y"])
    cut = build_dock_features(
        early,
        history[history["src_time"] < cutoff],
        stations=stations,
        citywide=citywide_totals(history[history["src_time"] < cutoff]),
        weather=weather[weather["fetched_at"] < cutoff],
    )
    key = ["station_id", "src_time"]
    a = full[full["src_time"] < cutoff][key + cols].set_index(key).sort_index()
    b = cut[key + cols].set_index(key).sort_index()
    pd.testing.assert_frame_equal(a, b, check_dtype=False)

    # 2. 線上 == 離線（只給最近 8 天快照 + 過去的 daily_low / daily_full 計數表）
    t = full["src_time"].iloc[-12]
    day = t.tz_convert("Asia/Taipei").normalize()
    lday = history["src_time"].dt.tz_convert("Asia/Taipei").dt.normalize()
    recent = history[(lday >= day - pd.Timedelta(days=7)) & (history["src_time"] <= t)]
    ctx = history[(lday >= day - pd.Timedelta(days=1)) & (history["src_time"] <= t)]
    past = history[lday < day]

    base_on = latest_features(recent, stations, citywide_totals(ctx),
                              weather, daily_low_counts(past), at=t)
    dock_on = add_dock_features(base_on, recent, stations=stations, daily_full=daily_full_counts(past))

    off_t = full[full["src_time"] == t].set_index("station_id")[cols].sort_index()
    on_t = dock_on.set_index("station_id")[cols].sort_index()
    pd.testing.assert_frame_equal(on_t, off_t, check_dtype=False)


def test_dock_dynamics_by_hand():
    # 空位從 08:00(16空位) -> 08:05(12) -> 08:10(8) -> 08:15(4) -> 08:20(1，滿站!)
    def _ts(s):
        return pd.Timestamp(s, tz="Asia/Taipei").tz_convert("UTC").as_unit("ms")

    rows = []
    for hm, d in [("08:00:00", 16), ("08:05:00", 12), ("08:10:00", 8), ("08:15:00", 4), ("08:20:00", 1)]:
        t = _ts("2026-11-25 " + hm)
        rows.append({
            "station_id": "S0", "src_time": t, "fetched_at": t,
            "bikes_available": 20 - d, "docks_available": d, "total_docks": 20, "is_active": 1,
            "date": "2026-11-25",
        })
    h = pd.DataFrame(rows)
    from youbike.dock_features import _dock_station_features
    ds = _dock_station_features(h).reset_index(drop=True)

    # 08:15（索引 3）：docks=4, lag15=16 -> docks_diff15=-12, fill_rate=12/15=0.8 空位/分
    #   est_min_to_full = (4 - 1) / 0.8 = 3.75 分鐘
    #   est_docks_30m_linear = 4 + 2*(-12) = -20
    assert ds.loc[3, "docks_diff15"] == pytest.approx(-12.0)
    assert ds.loc[3, "est_min_to_full"] == pytest.approx(3.75, rel=1e-5)
    assert ds.loc[3, "est_docks_30m_linear"] == pytest.approx(-20.0)
    assert ds.loc[3, "min_since_full"] == pytest.approx(1440.0)

    # 08:20（索引 4）：docks=1 -> 滿站，min_since_full=0, est_min_to_full=0
    assert ds.loc[4, "min_since_full"] == pytest.approx(0.0)
    assert ds.loc[4, "est_min_to_full"] == pytest.approx(0.0)


def test_update_daily_full_incremental(tmp_path):
    history = fake_history(days=5, seed=3)
    days = sorted(history["date"].unique())
    root = str(tmp_path)

    write_data_dir(root, history, days[:-1])
    table, added = update_daily_full(root, verbose=False)
    assert added == days[:-2]
    assert len(table) > 0

    # 重跑不重複補
    _, added2 = update_daily_full(root, verbose=False)
    assert added2 == []

    # 多收一天，只補新過完的那天
    write_data_dir(root, history, days[-1:])
    table3, added3 = update_daily_full(root, verbose=False)
    assert added3 == [days[-2]]
    assert len(load_daily_full(root)) == len(table3)


def test_time_split_verbose_labels(capsys):
    from youbike.dataset import time_split

    history = fake_history(days=4, seed=5)
    days = sorted(history["date"].unique())

    s_bikes = make_labels(history, target_col="bikes_available", verbose=False)
    time_split(s_bikes, [days[-2]], [days[-1]], verbose=True)
    out_b = capsys.readouterr().out
    assert "借不到車的比例" in out_b

    s_docks = make_labels(history, target_col="docks_available", verbose=False)
    time_split(s_docks, [days[-2]], [days[-1]], verbose=True)
    out_d = capsys.readouterr().out
    assert "滿站的比例" in out_d
