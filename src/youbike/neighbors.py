"""
phase 6-2：空間外溢特徵 —— 附近站點現在的車況（src/youbike/neighbors.py）。

┌─ 為什麼加這組特徵（回應 phase 5-4 失敗案例）────────────────────────┐
│ 5-4 發現 34% 的借不到發生在「現在還有 >= 2 台、突然被借光」，        │
│ 集中在捷運站多出口（大安站 4/5 號出口、信義安和 1/4 號出口、古亭）    │
│ 與臺大教學館周邊。                                                  │
│                                                                    │
│ 物理直覺很單純：當隔壁 100 公尺的出口已經空了，要借車的人會立刻     │
│ 走到這一站。原本的模型只看「這一站自己」和「全台北 1800 站總數」，   │
│ 中間少了一層「周圍幾百公尺的即時狀況」。                            │
└────────────────────────────────────────────────────────────────────┘

┌─ 防偷看未來 & 線上＝離線的保證 ────────────────────────────────────┐
│ 1. 每個時刻 t 的鄰近站特徵，只用「同一時刻 t」鄰近站的車數，        │
│    以及「t 與 t - 15 分鐘」的鄰近站變化（diff15），完全不碰未來。   │
│ 2. 半徑 400 公尺內採用反距離權重 w = 1 / (距離公尺 + 50)：          │
│    50 公尺隔壁出口的權重是 400 公尺外的 4.5 倍。                    │
│    （實測大安區＋校區 stations.parquet 共 283 站，最大最近鄰距離為 309 公尺，│
│     400 公尺可確保每一站至少有 2 個以上鄰居。）                     │
│ 3. 某時刻未營運／未出現的站點自動權重為 0，所以未來才新增的站       │
│    在它啟用前的時刻完全不會影響計算（零洩漏）。                     │
└────────────────────────────────────────────────────────────────────┘
"""

import numpy as np
import pandas as pd

# 鄰近站搜尋半徑（公尺）與反距離權重平滑常數（公尺）
NEIGHBOR_RADIUS_M = 400.0
IDW_SMOOTH_M = 50.0
LOW_BIKES = 1

NEIGHBOR_FEATURES = [
    "nbr_fill_ratio",     # 鄰近 400m 站點加權平均填滿率（sum(w*bikes) / sum(w*docks)）
    "nbr_low_frac",       # 鄰近 400m 內已經 <= 1 台的站點加權比例
    "nbr_bikes_mean",     # 鄰近 400m 站點加權平均可借車數
    "nbr_diff15_mean",    # 鄰近 400m 站點過去 15 分鐘加權平均淨變化
    "nbr_nearest_bikes",  # 距離最近且當下營運中的鄰近站可借車數
]


def _haversine_matrix(lat_deg, lon_deg):
    """計算兩兩站點之間的球面距離（公尺），回傳 (S, S) float64 矩陣。"""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    dist_m = 6371000.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    np.fill_diagonal(dist_m, np.inf)
    return dist_m


def neighbor_features(samples, station_feats, stations,
                      radius_m=NEIGHBOR_RADIUS_M, smooth_m=IDW_SMOOTH_M):
    """
    為 samples 的每一列 (station_id, src_time) 計算 5 個鄰近站空間特徵。

    參數：
        samples        要算特徵的樣本表（至少含 station_id, src_time）
        station_feats  features.station_features(history) 的結果
                       （至少含 station_id, src_time, bikes_available, total_docks, diff15）
        stations       站點基本資料（station_id, lat, lon）
        radius_m       鄰近站半徑（公尺，預設 400）
        smooth_m       反距離權重分母平滑常數（公尺，預設 50）

    回傳與 samples 同 index 的 DataFrame，欄位為 NEIGHBOR_FEATURES（float32）。
    """
    if samples.empty:
        return pd.DataFrame(columns=NEIGHBOR_FEATURES, index=samples.index, dtype="float32")

    # 只取 samples 會用到的時刻：上線時只有 1 個時刻（毫秒級完成），離線時涵蓋全部時刻
    want_times = pd.Index(samples["src_time"].unique()).sort_values()
    sub = station_feats[station_feats["src_time"].isin(want_times)]

    # 站點清單：只取真的出現在 sub 或 samples、且 stations 裡有經緯度的站（依 station_id 排序確保可重現）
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

    # 建立 (S, S) 反距離權重矩陣 W：只保留距離 <= radius_m 且不是自己的鄰居
    dist_m = _haversine_matrix(np.where(valid_geo, lat, 0.0), np.where(valid_geo, lon, 0.0))
    # 經緯度缺失的站不當任何人的鄰居、也沒有鄰居
    dist_m[~valid_geo, :] = np.inf
    dist_m[:, ~valid_geo] = np.inf

    in_radius = dist_m <= radius_m
    W = np.where(in_radius, 1.0 / (dist_m + smooth_m), 0.0)   # float64 (S, S)

    # 把 sub 轉成緊湊的 (T, S) 矩陣（比 pivot 快很多且不耗記憶體）
    r_idx = sub["src_time"].map(time_to_row).to_numpy(dtype=np.intp)
    c_idx = sub["station_id"].map(sid_to_col).to_numpy(dtype=np.intp)

    bikes_arr = sub["bikes_available"].to_numpy(dtype=np.float64)
    docks_arr = sub["total_docks"].to_numpy(dtype=np.float64)
    diff15_arr = sub["diff15"].to_numpy(dtype=np.float64)

    B = np.full((n_t, n_s), np.nan, dtype=np.float64)
    D = np.full((n_t, n_s), np.nan, dtype=np.float64)
    G = np.full((n_t, n_s), np.nan, dtype=np.float64)

    B[r_idx, c_idx] = bikes_arr
    D[r_idx, c_idx] = docks_arr
    G[r_idx, c_idx] = diff15_arr

    # 有效遮罩（1.0 = 該時刻有有效數值，0.0 = 缺值或未營運）
    M_b = np.isfinite(B).astype(np.float64)
    M_d = (np.isfinite(D) & (D > 0) & np.isfinite(B)).astype(np.float64)
    M_g = np.isfinite(G).astype(np.float64)

    B0 = np.where(M_b > 0, B, 0.0)
    D0 = np.where(M_d > 0, D, 0.0)
    L0 = np.where(M_b > 0, (B <= LOW_BIKES).astype(np.float64), 0.0)
    G0 = np.where(M_g > 0, G, 0.0)

    # 一次矩陣乘法算出所有 (時刻, 站) 的反距離加權鄰近指標
    WT = W.T
    w_sum_b = M_b @ WT
    w_sum_d = D0 @ WT
    w_sum_g = M_g @ WT

    with np.errstate(divide="ignore", invalid="ignore"):
        nbr_bikes_mean = np.where(w_sum_b > 0, (B0 @ WT) / w_sum_b, np.nan)
        nbr_low_frac = np.where(w_sum_b > 0, (L0 @ WT) / w_sum_b, np.nan)
        nbr_fill_ratio = np.where(w_sum_d > 0, (np.where(M_d > 0, B, 0.0) @ WT) / w_sum_d, np.nan)
        nbr_diff15_mean = np.where(w_sum_g > 0, (G0 @ WT) / w_sum_g, np.nan)

    # 距離最近且當下有資料的鄰近站可借車數（依距離由近到遠排序，同距離以站號排序）
    nbr_nearest_bikes = np.full((n_t, n_s), np.nan, dtype=np.float64)
    present_bool = M_b > 0
    row_arange = np.arange(n_t)
    for i in range(n_s):
        nbrs = np.where(in_radius[i])[0]
        if len(nbrs) == 0:
            continue
        # 依距離由近到遠排（nbrs 已按 station_id 排序，stable sort 保證同距離可重現）
        order = nbrs[np.argsort(dist_m[i, nbrs], kind="mergesort")]
        pres = present_bool[:, order]
        has_any = pres.any(axis=1)
        if has_any.any():
            first_k = pres[has_any].argmax(axis=1)
            nearest_col = order[first_k]
            nbr_nearest_bikes[row_arange[has_any], i] = B[row_arange[has_any], nearest_col]

    # 對應回 samples 的每一列
    sr = samples["src_time"].map(time_to_row).to_numpy(dtype=np.intp)
    sc = samples["station_id"].map(sid_to_col).to_numpy(dtype=np.intp)

    return pd.DataFrame({
        "nbr_fill_ratio": nbr_fill_ratio[sr, sc].astype("float32"),
        "nbr_low_frac": nbr_low_frac[sr, sc].astype("float32"),
        "nbr_bikes_mean": nbr_bikes_mean[sr, sc].astype("float32"),
        "nbr_diff15_mean": nbr_diff15_mean[sr, sc].astype("float32"),
        "nbr_nearest_bikes": nbr_nearest_bikes[sr, sc].astype("float32"),
    }, index=samples.index)
