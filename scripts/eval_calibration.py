"""
phase 5-3：上線機率校正與模型衰退檢查。

這個腳本回答兩個實戰問題：
  1. 機率校正準不準？
     - 模型說「70% 會借不到」的時候，實際上是不是真的約 7 成沒車？
     - 網頁上的綠燈 / 黃燈 / 紅燈，實際借不到車的比例各是多少？
     - 大安區、校區、尖峰、放假日各自有沒有系統性高估或低估風險？
  2. 模型有沒有隨時間變不準（衰退／漂移）？
     - 第 1 週 vs 第 2 週（以及最公平的「第 1 週平日 vs 第 2 週平日」），
       排序能力（PR-AUC、領先維持現狀幅度）、校正（ECE、偏差）、亮燈精確率有沒有下滑？
     - 「每月重訓一次（下次約 12/21）」的節奏合不合理？

用法：
    python scripts/eval_calibration.py                              # 預設評到昨天為止
    python scripts/eval_calibration.py --start 2026-11-22 --end 2026-12-04
    python scripts/eval_calibration.py --include-today
    python scripts/eval_calibration.py --no-save

結果預設另存到 data/processed/online/（已在 .gitignore，不上傳 git）：
    calibration_bins.csv      全天 10 格機率校正表
    calibration_summary.csv   各切面 ECE / Brier / 偏差總結
    website_tiers.csv         網頁三級燈號實測表
    weekly_drift.csv          每週對比（全週 + 只比平日）
    daily_drift.csv           逐日校正與排序趨勢
"""

import argparse
import os

import pandas as pd

from youbike.data import REPO_ROOT, default_data_dir
from youbike.online_eval import (
    calibration_summary,
    calibration_table,
    daily_drift,
    drift_slope,
    website_tier_table,
    weekly_drift,
)
from youbike.predictions import load_outcomes

OUT_DIR = os.path.join(REPO_ROOT, "data", "processed", "online")


def yesterday_taipei():
    now = pd.Timestamp.now(tz="Asia/Taipei")
    return (now - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _print_table(df, pct_cols=(), signed_pct_cols=(), float3_cols=(), signed3_cols=(), int_cols=()):
    show = df.copy()
    for col in int_cols:
        if col in show.columns:
            show[col] = show[col].map(lambda x: "—" if pd.isna(x) else "{:,}".format(int(x)))
    for col in pct_cols:
        if col in show.columns:
            show[col] = show[col].map(lambda x: "—" if pd.isna(x) else "{:.1%}".format(x))
    for col in signed_pct_cols:
        if col in show.columns:
            show[col] = show[col].map(lambda x: "—" if pd.isna(x) else "{:+.1%}".format(x))
    for col in float3_cols:
        if col in show.columns:
            show[col] = show[col].map(lambda x: "—" if pd.isna(x) else "{:.3f}".format(x))
    for col in signed3_cols:
        if col in show.columns:
            show[col] = show[col].map(lambda x: "—" if pd.isna(x) else "{:+.3f}".format(x))

    try:
        import tabulate  # noqa: F401
        print(show.to_markdown(index=False))
    except ImportError:
        print(show.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="檢查上線模型的機率校正與時間衰退")
    ap.add_argument("--start", default=None, help="開始日期 YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="結束日期 YYYY-MM-DD（預設昨天）")
    ap.add_argument("--include-today", action="store_true", help="包含今天已滿 30 分鐘的預測")
    ap.add_argument("--model-version", nargs="+", default=None, help="只檢查特定模型版本")
    ap.add_argument("--bins", type=int, default=10, help="機率校正分幾格（預設 10 格，每 10%% 一格）")
    ap.add_argument("--data-dir", default=None, help="資料資料夾（預設 data-branch/）")
    ap.add_argument("--out-dir", default=OUT_DIR, help="CSV 輸出資料夾")
    ap.add_argument("--no-save", action="store_true", help="只印結果，不存 CSV")
    args = ap.parse_args()

    data_dir = args.data_dir or default_data_dir()
    end = args.end if args.end is not None else (None if args.include_today else yesterday_taipei())
    model_version = (
        args.model_version[0] if args.model_version and len(args.model_version) == 1
        else args.model_version
    )

    df = load_outcomes(
        start=args.start,
        end=end,
        model_version=model_version,
        threshold=1,
        with_station_info=True,
        drop_unmatched=True,
        data_dir=data_dir,
        verbose=True,
    )
    if df.empty:
        raise SystemExit("指定範圍內沒有任何對到答案的預測紀錄。")

    cal_bins = calibration_table(df, n_bins=args.bins)
    cal_sum = calibration_summary(df, n_bins=args.bins)
    tiers = website_tier_table(df)
    wk_all = weekly_drift(df, weekdays_only=False, n_bins=args.bins)
    wk_wd = weekly_drift(df, weekdays_only=True, n_bins=args.bins)
    wk_both = pd.concat([wk_all, wk_wd], ignore_index=True)
    dy = daily_drift(df, n_bins=args.bins)

    print()
    print("=" * 72)
    print("phase 5-3：機率校正與穩定度檢查（{} ~ {}，{} 天、{:,} 筆）".format(
        df["date"].min(), df["date"].max(), df["date"].nunique(), len(df)))
    print("=" * 72)

    # --- 1. 機率校正分箱表 ---
    print()
    print("=== 1. 機率校正分箱表（偏差 = 預測 − 實際；正值代表高估風險）===")
    _print_table(
        cal_bins,
        int_cols=("樣本數",),
        pct_cols=("佔比", "平均預測機率", "實際發生率"),
        signed_pct_cols=("偏差",),
    )

    # --- 2. 網頁三級燈號實測 ---
    print()
    print("=== 2. 網頁三級燈號實測（對應 site/app.js）===")
    _print_table(
        tiers,
        int_cols=("樣本數",),
        pct_cols=("佔比", "平均預測機率", "實際發生率"),
        signed_pct_cols=("偏差",),
    )

    # --- 3. 各切面校正總結 ---
    print()
    print("=== 3. 各切面校正總結（ECE 越接近 0 越準；Brier Skill > 0 代表贏過只猜平均）===")
    _print_table(
        cal_sum,
        int_cols=("樣本數",),
        pct_cols=("平均預測機率", "實際發生率"),
        signed_pct_cols=("整體偏差",),
        float3_cols=("ECE", "Brier", "Brier Skill"),
    )

    # --- 4. 每週對比（衰退檢查）---
    print()
    print("=== 4. 週次對比（上面為全週、下面只比平日以排除週末天數與發生率干擾）===")
    _print_table(
        wk_both,
        int_cols=("天數", "樣本數"),
        pct_cols=("實際發生率", "平均預測機率", "亮燈精確率", "亮燈召回率"),
        signed_pct_cols=("整體偏差",),
        float3_cols=("ECE", "Brier", "維持現狀 PR-AUC", "模型 PR-AUC", "recall@P70"),
        signed3_cols=("PR-AUC 領先",),
    )

    # --- 5. 逐日校正與衰退斜率 ---
    print()
    print("=== 5. 逐日校正與表現趨勢 ===")
    show_dy = dy.drop(columns=["is_offday"])
    _print_table(
        show_dy,
        int_cols=("上線第幾天", "樣本數"),
        pct_cols=("實際發生率", "平均預測機率", "亮燈精確率", "亮燈召回率"),
        signed_pct_cols=("整體偏差",),
        float3_cols=("ECE", "Brier", "維持現狀 PR-AUC", "模型 PR-AUC", "recall@P70"),
        signed3_cols=("PR-AUC 領先",),
    )

    print()
    print("平日每週變化斜率（僅供趨勢參考，目前僅涵蓋 {} 個平日）：".format(int((~dy["is_offday"]).sum())))
    for metric, fmt in (
        ("模型 PR-AUC", "{:+.4f} / 週"),
        ("PR-AUC 領先", "{:+.4f} / 週"),
        ("ECE", "{:+.4f} / 週"),
        ("整體偏差", "{:+.2%} / 週"),
        ("亮燈精確率", "{:+.2%} / 週"),
    ):
        sl = drift_slope(dy, metric, weekdays_only=True)
        val = "（樣本不足）" if sl is None else fmt.format(sl)
        print("  {:<12}：{}".format(metric, val))

    if not args.no_save:
        os.makedirs(args.out_dir, exist_ok=True)
        cal_bins.to_csv(os.path.join(args.out_dir, "calibration_bins.csv"), index=False)
        cal_sum.to_csv(os.path.join(args.out_dir, "calibration_summary.csv"), index=False)
        tiers.to_csv(os.path.join(args.out_dir, "website_tiers.csv"), index=False)
        wk_both.to_csv(os.path.join(args.out_dir, "weekly_drift.csv"), index=False)
        dy.to_csv(os.path.join(args.out_dir, "daily_drift.csv"), index=False)
        print()
        print("校正與衰退報告已存到 {}".format(args.out_dir))


if __name__ == "__main__":
    main()
