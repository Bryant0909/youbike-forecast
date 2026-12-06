"""
phase 7：滿站「還不了車」（30 分鐘後可還空位 <= 1）的專屬特徵模組。

┌─ 為什麼獨立放在 dock_features.py，而不是塞回借車模型的 feature_columns() ─┐
│ 1. 借車模型（v2，47 特徵）剛剛完成驗證與上線，不動它就能確保零回歸。        │
│ 2. 滿站模型直接重用借車模型已算好的 47 個基礎特徵（現在車數/空位、lag、      │
│    鄰近站填滿率、天氣、日曆、臺大下課節次），再加上 9 個「空位／滿站鏡像」   │
│    特徵，共 56 個特徵。                                                    │
│ 3. 上線時 predict.py 只要讀一次 8 天快照、算一次基礎 47 特徵，              │
│    再花 <0.05 秒補這 9 欄，就能一次輸出「借不到」與「還不了」兩份預測！      │
└────────────────────────────────────────────────────────────────────────────┘

9 個滿站專屬特徵（全部嚴格只看 t 以前，零偷看未來，線上＝離線）：
    docks_diff15          現在空位 − 15 分鐘前空位（負值 = 車一直還進來、空位變少）
    min_since_full        距離上一次「可還空位 <= 1（滿站）」幾分鐘（現在已滿 = 0）
    est_min_to_full       照近 15 分鐘空位減少速率，預估幾分鐘內降到 <= 1 空位（上限 240）
    est_docks_30m_linear  線性外推 30 分鐘後的空位數（docks + 2 * docks_diff15）
    nbr_full_frac         半徑 400m 內已經滿站（<= 1 空位）的鄰近站反距離加權比例
    nbr_nearest_docks     距離最近且營運中的鄰近站當下可還空位數
    full_rate_all         過去這站滿站（<= 1 空位）的比例（嚴格早於當天）
    full_rate_slot        過去同種日子×答案時刻小時的滿站比例（嚴格早於當天）
    full_rate_slot_smooth 貝氏平滑後的滿站比例（往同區同時段先驗拉回）
"""

import numpy as np
import pandas as pd

from youbike.dataset import HORIZON_MIN
from youbike.features import (
    COLDSTART_PRIOR_N,
    MAX_EST_MIN_TO_LOW,
    MAX_SINCE_LOW_MIN,
    _past_days_counts,
    _past_days_rate,
    _value_at,
    build_features,
    feature_columns,
)
from youbike.neighbors import IDW_SMOOTH_M, NEIGHBOR_RADIUS_M, _haversine_matrix

LOW_DOCKS = 1

DOCK_EXTRA_FEATURES = [
    "docks_diff15",
    "min_since_full",
    "est_min_to_full",
    "est_docks_30m_linear",
    "nbr_full_frac",
    "nbr_nearest_docks",
    "full_rate_all",
    "full_rate_slot",
    "full_rate_slot_smooth",
]


def dock_feature_columns():
    """滿站模型使用的全部特徵清單（基礎 47 欄 + 滿站專屬 9 欄 = 56 欄）。"""
    return feature_columns() + list(DOCK_EXTRA_FEATURES)


def daily_full_counts(history):
    """
    每站、每天、每小時「可還空位 <= 1（滿站）」的筆數（欄名沿用 low）與總筆數（n）。
    結構跟 features.daily_low_counts() 完全相同，供 profiles/daily_full.parquet 存檔。
    """
    from youbike.calendar_tw import is_offday

    h = history[["station_id", "src_time", "docks_available"]].copy()
    local = h["src_time"].dt.tz_convert("Asia/Taipei")
    h["day"] = local.dt.normalize().dt.tz_localize(None)
    h["hour"] = local.dt.hour.astype("int8")
    off = {d: is_offday(d) for d in h["day"].unique()}
    h["offday"] = h["day"].map(off).astype(bool)
    h["low"] = (h["docks_available"] <= LOW_DOCKS).astype("int32")
    return (
        h.groupby(["station_id", "day", "offday", "hour"], observed=True)["low"]
        .agg(low="sum", n="count")
        .reset_index()
    )


def _dock_station_features(history):
    """從 history 算出每站每個時刻的空位動態（docks_diff15、min_since_full、est_min_to_full、est_docks_30m_linear）。"""
    h = history.sort_values(["station_id", "src_time"]).reset_index(drop=True)
    out = h[["station_id", "src_time", "docks_available"]].copy()

    docks = h["docks_available"].to_numpy(dtype=np.float64)
    lag15 = _value_at(h, h["station_id"], h["src_time"] - pd.Timedelta(minutes=15),
                      col="docks_available")
    lag30 = _value_at(h, h["station_id"], h["src_time"] - pd.Timedelta(minutes=30),
                      col="docks_available")
    diff15 = docks - lag15  # 負值 = 空位正在變少（車不斷還進來）

    # 距離上次滿站（docks_available <= 1）多久
    full_time = h["src_time"].where(h["docks_available"] <= LOW_DOCKS)
    last_full = full_time.groupby(h["station_id"]).ffill()
    since = (h["src_time"] - last_full).dt.total_seconds() / 60.0
    out["min_since_full"] = since.fillna(MAX_SINCE_LOW_MIN).clip(upper=MAX_SINCE_LOW_MIN).astype("float32")

    # 預估幾分鐘內降到 <= 1 空位
    fill_rate_15 = -diff15 / 15.0  # 正值 = 每分鐘淨減少幾個空位（淨還車速率）
    est_min = np.full(len(out), np.nan, dtype=np.float64)
    valid = np.isfinite(diff15)
    filling = valid & (fill_rate_15 > 0)
    est_min[valid & (~filling)] = MAX_EST_MIN_TO_LOW
    est_min[filling] = np.clip((docks[filling] - LOW_DOCKS) / fill_rate_15[filling],
                               0.0, MAX_EST_MIN_TO_LOW)
    est_min[docks <= LOW_DOCKS] = 0.0

    out["docks_diff15"] = diff15.astype("float32")
    out["docks_lag30"] = lag30.astype("float32")
    out["est_min_to_full"] = est_min.astype("float32")
    out["est_docks_30m_linear"] = (docks + 2.0 * diff15).astype("float32")
    return out


def _dock_neighbor_features(samples, history, stations,
                            radius_m=NEIGHBOR_RADIUS_M, smooth_m=IDW_SMOOTH_M):
    """計算半徑 400m 內鄰近站的滿站比例（nbr_full_frac）與最近營運鄰居空位數（nbr_nearest_docks）。"""
    cols = ["nbr_full_frac", "nbr_nearest_docks"]
    if samples.empty:
        return pd.DataFrame(columns=cols, index=samples.index, dtype="float32")

    want_times = pd.Index(samples["src_time"].unique()).sort_values()
    sub = history[history["src_time"].isin(want_times)]

    all_sids = sorted(set(sub["station_id"].unique()) | set(samples["station_id"].unique()))
    st_meta = (
        stations.drop_duplicates(subset=["station_id"], keep="first")
        .set_index("station_id")
        .reindex(all_sids)
    )
    lat = st_meta["lat"].to_numpy(dtype=np.float64)
    lon = st_meta["lon"].to_numpy(dtype=np.float64)
    valid_geo = np.isfinite(lat) & np.isfinite(lon)

    n_s = len(all_sids)
    n_t = len(want_times)
    sid_to_col = {sid: i for i, sid in enumerate(all_sids)}
    time_to_row = {t: i for i, t in enumerate(want_times)}

    dist_m = _haversine_matrix(np.where(valid_geo, lat, 0.0), np.where(valid_geo, lon, 0.0))
    dist_m[~valid_geo, :] = np.inf
    dist_m[:, ~valid_geo] = np.inf

    in_radius = dist_m <= radius_m
    W = np.where(in_radius, 1.0 / (dist_m + smooth_m), 0.0)

    r_idx = sub["src_time"].map(time_to_row).to_numpy(dtype=np.intp)
    c_idx = sub["station_id"].map(sid_to_col).to_numpy(dtype=np.intp)

    D = np.full((n_t, n_s), np.nan, dtype=np.float64)
    D[r_idx, c_idx] = sub["docks_available"].to_numpy(dtype=np.float64)

    M = np.isfinite(D).astype(np.float64)
    F0 = np.where(M > 0, (D <= LOW_DOCKS).astype(np.float64), 0.0)

    WT = W.T
    w_sum = M @ WT
    with np.errstate(divide="ignore", invalid="ignore"):
        nbr_full_frac = np.where(w_sum > 0, (F0 @ WT) / w_sum, np.nan)

    nbr_nearest_docks = np.full((n_t, n_s), np.nan, dtype=np.float64)
    present_bool = M > 0
    row_arange = np.arange(n_t)
    for i in range(n_s):
        nbrs = np.where(in_radius[i])[0]
        if len(nbrs) == 0:
            continue
        order = nbrs[np.argsort(dist_m[i, nbrs], kind="mergesort")]
        pres = present_bool[:, order]
        has_any = pres.any(axis=1)
        if has_any.any():
            first_k = pres[has_any].argmax(axis=1)
            nbr_nearest_docks[row_arange[has_any], i] = D[row_arange[has_any], order[first_k]]

    sr = samples["src_time"].map(time_to_row).to_numpy(dtype=np.intp)
    sc = samples["station_id"].map(sid_to_col).to_numpy(dtype=np.intp)

    return pd.DataFrame({
        "nbr_full_frac": nbr_full_frac[sr, sc].astype("float32"),
        "nbr_nearest_docks": nbr_nearest_docks[sr, sc].astype("float32"),
    }, index=samples.index)


def _dock_profile_features(samples, stations, daily_full):
    """計算過去滿站比例（full_rate_all、full_rate_slot、full_rate_slot_smooth），嚴格只用當天以前。"""
    from youbike.calendar_tw import is_offday

    daily_slot = daily_full[["station_id", "offday", "hour", "day", "low", "n"]]
    daily_all = (
        daily_full.groupby(["station_id", "day"], observed=True)[["low", "n"]]
        .sum()
        .reset_index()
    )

    s_local = samples["src_time"].dt.tz_convert("Asia/Taipei")
    t_local = (samples["src_time"] + pd.Timedelta(minutes=HORIZON_MIN)).dt.tz_convert("Asia/Taipei")
    t_day = t_local.dt.normalize().dt.tz_localize(None)
    lookup = pd.DataFrame({
        "station_id": samples["station_id"].to_numpy(),
        "day": s_local.dt.normalize().dt.tz_localize(None).to_numpy(),
        "hour": t_local.dt.hour.astype("int8").to_numpy(),
        "offday": t_day.map({d: is_offday(d) for d in t_day.unique()}).to_numpy(),
    })

    out = pd.DataFrame(index=samples.index)
    out["full_rate_all"], _ = _past_days_rate(daily_all, lookup, ["station_id"])
    out["full_rate_slot"], _ = _past_days_rate(daily_slot, lookup, ["station_id", "offday", "hour"])

    st = stations.drop_duplicates(subset=["station_id"], keep="first").set_index("station_id")
    is_campus_arr = samples["station_id"].map(st["district"]).eq("臺大公館校區").to_numpy()
    st_campus_map = st["district"].eq("臺大公館校區")
    daily_with_campus = daily_full.assign(
        is_campus=daily_full["station_id"].map(st_campus_map).eq(True)
    )
    daily_dist_slot = (
        daily_with_campus.groupby(["is_campus", "offday", "hour", "day"], observed=True)[["low", "n"]]
        .sum()
        .reset_index()
    )
    lookup_dist = lookup.assign(is_campus=is_campus_arr)
    prior_rate, _ = _past_days_rate(daily_dist_slot, lookup_dist, ["is_campus", "offday", "hour"])
    st_low, st_n, _ = _past_days_counts(daily_slot, lookup, ["station_id", "offday", "hour"])

    prior_f = prior_rate.astype(np.float64)
    st_low_0 = np.where(np.isfinite(st_low), st_low, 0.0)
    st_n_0 = np.where(np.isfinite(st_n), st_n, 0.0)
    smooth = np.where(
        np.isfinite(prior_f),
        (st_low_0 + COLDSTART_PRIOR_N * prior_f) / (st_n_0 + COLDSTART_PRIOR_N),
        out["full_rate_slot"].to_numpy(dtype=np.float64),
    )
    out["full_rate_slot_smooth"] = smooth.astype("float32")
    return out


def add_dock_features(base_df, history, stations=None, daily_full=None):
    """
    在已算好的基礎 47 特徵表（base_df）上，接上 9 個滿站專屬特徵。
    上線時 predict.py 直接把 latest_features() 的結果傳進來，避免重複算基礎特徵。
    """
    if stations is None:
        from youbike.data import load_stations
        stations = load_stations()
    daily = daily_full_counts(history) if daily_full is None else daily_full

    ds = _dock_station_features(history)
    dyn_cols = ["docks_diff15", "docks_lag30", "min_since_full", "est_min_to_full", "est_docks_30m_linear"]
    out = base_df.merge(
        ds[["station_id", "src_time"] + dyn_cols],
        on=["station_id", "src_time"],
        how="left",
        validate="one_to_one",
    )
    if len(out) != len(base_df):
        raise AssertionError("接滿站特徵之後列數變了，(站, 時間) 可能有重複")

    nf = _dock_neighbor_features(out, history, stations)
    out[["nbr_full_frac", "nbr_nearest_docks"]] = nf[["nbr_full_frac", "nbr_nearest_docks"]]

    pf = _dock_profile_features(out, stations, daily)
    out[["full_rate_all", "full_rate_slot", "full_rate_slot_smooth"]] = pf[
        ["full_rate_all", "full_rate_slot", "full_rate_slot_smooth"]
    ]
    return out


def build_dock_features(samples, history, stations=None, citywide=None,
                        weather=None, daily_low=None, daily_full=None):
    """離線／測試一次算齊滿站模型的 56 個特徵。"""
    base = build_features(
        samples, history, stations=stations, citywide=citywide,
        weather=weather, daily_low=daily_low,
    )
    return add_dock_features(base, history, stations=stations, daily_full=daily_full)
