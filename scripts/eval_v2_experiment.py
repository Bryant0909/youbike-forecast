"""
phase 6：v1 vs v2 特徵改進的多段 walk-forward 統一評測腳本。

為什麼需要獨立的四段評測腳本？
  原本 phase 3 的 FOLDS 只涵蓋到 11/02（資料只有 4 週）。現在已經累積到 12/05（62 天），
  涵蓋 10 月、11 月、以及上線後的兩週（含 11/30 新啟用的冷啟動站點臺科大側門）。
  用四段時間切分（每段都嚴格用驗證期以前訓練 + purge）測同一組切面：
    - 全天、尖峰、大安區、校區（PR-AUC、recall@P70）
    - 「現在 >= 2 台突然被借光」（PR-AUC —— 直接驗收 5-4 第一大痛點）
    - Brier Score（確認機率校正沒有變差）

用法：
    python scripts/eval_v2_experiment.py                     # 跑目前全部特徵
    python scripts/eval_v2_experiment.py --groups station calendar profile citywide weather
    python scripts/eval_v2_experiment.py --tag v1_baseline   # 另存結果到 data/processed/v2/
    python scripts/eval_v2_experiment.py --ablation          # 逐組拿掉做消融實驗
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from youbike.data import MODEL_DISTRICTS, REPO_ROOT, load_snapshots
from youbike.dataset import make_labels, time_split
from youbike.evaluate import average_precision, is_peak, recall_at_precision
from youbike.features import FEATURE_GROUPS, build_features, feature_columns
from youbike.model import predict, train

OUT_DIR = os.path.join(REPO_ROOT, "data", "processed", "v2")
END = "2026-12-05"

# 四段 walk-forward 測試期（每段驗證 2~4 天、測試 4~7 天，共涵蓋 23 天測試樣本）
V2_FOLDS = {
    "F1_11月初":  (["2026-10-28", "2026-10-29"],
                   ["2026-10-30", "2026-10-31", "2026-11-01", "2026-11-02"]),
    "F2_11月中":  (["2026-11-10", "2026-11-11"],
                   ["2026-11-12", "2026-11-13", "2026-11-14", "2026-11-15", "2026-11-16"]),
    "F3_上線W1":  (["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-21"],
                   ["2026-11-22", "2026-11-23", "2026-11-24", "2026-11-25",
                    "2026-11-26", "2026-11-27", "2026-11-28"]),
    "F4_上線W2":  (["2026-11-25", "2026-11-26", "2026-11-27", "2026-11-28"],
                   ["2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02",
                    "2026-12-03", "2026-12-04", "2026-12-05"]),
}


def eval_fold(X, valid_days, test_days, features, seed=0):
    """訓練並回傳測試期在所有關鍵指標上的成績 dict。"""
    tr, va, te = time_split(X, valid_days, test_days, verbose=False)
    model = train(tr, va, features, seed=seed, verbose=False)
    score = predict(model, te, features)

    y = te["y"].to_numpy(dtype=bool)
    s = np.asarray(score, dtype=float)
    campus = te["is_campus"].to_numpy(dtype=bool)
    peak = is_peak(te).to_numpy(dtype=bool)
    now_ge2 = (te["bikes_available"] >= 2).to_numpy(dtype=bool)
    cold = (te["station_id"] == "500101266").to_numpy(dtype=bool)

    return {
        "n_trees": int(model.best_iteration_),
        "all_ap": average_precision(y, s),
        "all_r70": recall_at_precision(y, s, 0.7),
        "peak_ap": average_precision(y[peak], s[peak]),
        "peak_r70": recall_at_precision(y[peak], s[peak], 0.7),
        "daan_ap": average_precision(y[~campus], s[~campus]),
        "daan_r70": recall_at_precision(y[~campus], s[~campus], 0.7),
        "campus_ap": average_precision(y[campus], s[campus]),
        "campus_r70": recall_at_precision(y[campus], s[campus], 0.7),
        "now_ge2_ap": average_precision(y[now_ge2], s[now_ge2]),
        "cold_ap": average_precision(y[cold], s[cold]) if cold.any() and y[cold].any() else np.nan,
        "brier": float(np.mean((s - y.astype(float)) ** 2)),
    }


def run_setting(X, name, features):
    rows = []
    for fold, (vdays, tdays) in V2_FOLDS.items():
        t0 = time.time()
        res = eval_fold(X, vdays, tdays, features)
        rows.append({"設定": name, "段": fold, **res})
        print(
            "  {} | {} ({:3d} 棵樹, {:4.1f}s): 全天 {:.4f} (R70 {:.4f}) | "
            "尖峰 {:.4f} | 大安 {:.4f} | 突然借光 {:.4f} | Brier {:.4f}".format(
                name, fold, res["n_trees"], time.time() - t0,
                res["all_ap"], res["all_r70"], res["peak_ap"],
                res["daan_ap"], res["now_ge2_ap"], res["brier"],
            ),
            flush=True,
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description="phase 6 四段 walk-forward 特徵評測")
    ap.add_argument("--end", default=END)
    ap.add_argument("--groups", nargs="+", default=None, help="只用指定特徵組")
    ap.add_argument("--tag", default="current", help="結果檔名標籤")
    ap.add_argument("--ablation", action="store_true", help="逐組拿掉做消融實驗")
    ap.add_argument("--v2-ablation", action="store_true", help="比較 v1 與各組 v2 候選特徵的累加消融")
    args = ap.parse_args()

    t0 = time.time()
    print("讀取 9/30 ~ {} 快照並計算特徵…".format(args.end), flush=True)
    history = load_snapshots(end=args.end, district=MODEL_DISTRICTS, verbose=False)
    samples = make_labels(history, threshold=1, verbose=False)
    X = build_features(samples, history)
    print("特徵計算完成：{:,} 筆、{} 欄特徵（耗時 {:.1f}s）".format(
        len(X), len(feature_columns()), time.time() - t0), flush=True)

    all_rows = []
    if args.v2_ablation:
        base = ["station", "calendar", "profile", "citywide", "weather"]
        combos = [
            ("v1_base", base),
            ("+neighbor", base + ["neighbor"]),
            ("+nbr+dynamics", base + ["neighbor", "dynamics"]),
            ("+nbr+coldstart", base + ["neighbor", "coldstart"]),
            ("+nbr+dyn+cold", base + ["neighbor", "dynamics", "coldstart"]),
            ("+nbr+dyn+cold+bell", base + ["neighbor", "dynamics", "coldstart", "ntu_bell"]),
        ]
        for cname, cgroups in combos:
            all_rows += run_setting(X, cname, feature_columns(cgroups))
    elif args.ablation:
        groups_all = list(FEATURE_GROUPS)
        all_rows += run_setting(X, "全部特徵", feature_columns(groups_all))
        for g in groups_all:
            sub = [x for x in groups_all if x != g]
            all_rows += run_setting(X, "拿掉 " + g, feature_columns(sub))
    else:
        feats = feature_columns(args.groups)
        label = args.tag
        all_rows += run_setting(X, label, feats)

    tbl = pd.DataFrame(all_rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = "v2_ablation" if args.v2_ablation else args.tag
    out_path = os.path.join(OUT_DIR, "bench_{}.csv".format(tag))
    tbl.to_csv(out_path, index=False)

    print()
    print("=== 四段平均成績 ===")
    metrics = ["all_ap", "all_r70", "peak_ap", "peak_r70", "daan_ap", "daan_r70", "campus_ap", "now_ge2_ap", "cold_ap", "brier"]
    avg = tbl.groupby("設定", sort=False)[metrics].mean()
    print(avg.round(4).to_string())
    if args.v2_ablation and "v1_base" in avg.index:
        print()
        print("=== 與 v1_base 相比的變化（正值 = 進步；Brier 負值 = 進步）===")
        print((avg - avg.loc["v1_base"]).drop(index="v1_base").round(4).to_string())
    elif args.ablation and "全部特徵" in avg.index:
        print()
        print("=== 拿掉一組後跟「全部特徵」的變化（負值 = 該組有幫助；Brier 相反，正值 = 該組有幫助）===")
        print((avg - avg.loc["全部特徵"]).drop(index="全部特徵").round(4).to_string())
    print("\n結果存到", out_path)


if __name__ == "__main__":
    main()
