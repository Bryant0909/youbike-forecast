"""
phase 5-2：上線真實成績單 —— 用真實上線後的預測去對 30 分鐘後的實際車數。

這個腳本回答四個問題：
  1. 上線後的真實表現，跟上線前驗證集（model_card.json）相比有沒有落差？
  2. 在全天、尖峰、大安區、校區、平日、放假日，上線模型是否穩定贏過 Baseline「維持現狀」？
  3. 網頁上鎖定門檻亮起高風險紅燈（alert=True）時，真實精確率是不是真的有 70% 左右？
  4. 逐日看下來，每一天的表現是否穩定、有沒有某天特別差？

用法：
    python scripts/eval_online.py                              # 預設評到昨天為止
    python scripts/eval_online.py --start 2026-11-22 --end 2026-12-04
    python scripts/eval_online.py --include-today              # 把今天已經過 30 分鐘的也算進去
    python scripts/eval_online.py --model-version 2026-11-21   # 只看特定模型版本
    python scripts/eval_online.py --no-save                    # 只印出來，不寫 CSV

結果預設另存到 data/processed/online/（已在 .gitignore，不上傳 git）：
    scorecard_le1.csv      主目標（<= 1）成績單
    scorecard_le0.csv      輔助指標（<= 0）成績單
    alert_scorecard.csv    網頁實際亮燈警告表現
    daily_online.csv       逐日成績趨勢
"""

import argparse
import json
import os

import pandas as pd

from youbike.data import REPO_ROOT, default_data_dir
from youbike.online_eval import (
    MIN_PRECISIONS,
    alert_scorecard,
    daily_scorecard,
    online_scorecard,
)
from youbike.predictions import load_outcomes

MODEL_DIR = os.path.join(REPO_ROOT, "models")
OUT_DIR = os.path.join(REPO_ROOT, "data", "processed", "online")


def yesterday_taipei():
    """回傳台北時間的昨天（YYYY-MM-DD）；預設不包含還在收的今天。"""
    now = pd.Timestamp.now(tz="Asia/Taipei")
    return (now - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _load_model_card(model_dir):
    path = os.path.join(model_dir, "model_card.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _print_table(df, pct_cols=(), float3_cols=(), signed3_cols=(), int_cols=()):
    """把數字格式化後印成乾淨表格（有裝 tabulate 就印 Markdown，沒有就純文字）。"""
    show = df.copy()
    for col in int_cols:
        if col in show.columns:
            show[col] = show[col].map("{:,}".format)
    for col in pct_cols:
        if col in show.columns:
            show[col] = show[col].map("{:.1%}".format)
    for col in float3_cols:
        if col in show.columns:
            show[col] = show[col].map("{:.3f}".format)
    for col in signed3_cols:
        if col in show.columns:
            show[col] = show[col].map("{:+.3f}".format)

    try:
        import tabulate  # noqa: F401
        print(show.to_markdown(index=False))
    except ImportError:
        print(show.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="計算上線後的真實預測成績單")
    ap.add_argument("--start", default=None, help="開始日期 YYYY-MM-DD（預設從最早的預測紀錄開始）")
    ap.add_argument("--end", default=None, help="結束日期 YYYY-MM-DD（預設昨天；搭配 --include-today 不限）")
    ap.add_argument("--include-today", action="store_true",
                    help="包含今天已滿 30 分鐘的預測（未指定 --end 時生效）")
    ap.add_argument("--model-version", nargs="+", default=None,
                    help="只評估指定的模型版本（可給多個）")
    ap.add_argument("--data-dir", default=None, help="資料資料夾（預設 data-branch/）")
    ap.add_argument("--model-dir", default=MODEL_DIR, help="模型資料夾（讀 model_card.json 用）")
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

    sc_le1 = online_scorecard(df, target_col="y", min_precisions=MIN_PRECISIONS)
    sc_le0 = online_scorecard(df, target_col="y_le0", min_precisions=MIN_PRECISIONS)
    al = alert_scorecard(df, threshold=1)
    daily = daily_scorecard(df, min_precision=0.7)

    # --- 摘要：上線後真實表現 vs 上線前驗證成績 ---
    print()
    print("=" * 72)
    print("上線真實表現摘要（{} ~ {}，共 {} 天、{:,} 筆有效樣本）".format(
        df["date"].min(), df["date"].max(), df["date"].nunique(), len(df)))
    print("=" * 72)

    all_model = sc_le1[(sc_le1["時段"] == "全天") & (sc_le1["模型"] == "② 上線模型")].iloc[0]
    all_pers = sc_le1[(sc_le1["時段"] == "全天") & (sc_le1["模型"] == "① 維持現狀")].iloc[0]
    all_alert = al[(al["時段"] == "全天") & (al["做法"].str.startswith("上線亮燈"))].iloc[0]

    print("上線實測（全天 <= 1）：")
    print("  PR-AUC          = {:.3f}（維持現狀 {:.3f}，領先 {:+.3f}）".format(
        all_model["PR-AUC"], all_pers["PR-AUC"], all_model["PR-AUC"] - all_pers["PR-AUC"]))
    print("  recall@P70      = {:.3f}（維持現狀 {:.3f}，領先 {:+.3f}）".format(
        all_model["recall@P70"], all_pers["recall@P70"],
        all_model["recall@P70"] - all_pers["recall@P70"]))
    print("  實際亮燈精確率  = {:.1%}（召回率 {:.1%}，亮燈率 {:.1%}）".format(
        all_alert["實際精確率"], all_alert["實際召回率"], all_alert["亮燈率"]))
    print("  實際發生率(<=1) = {:.1%}；預測平均延遲（中位數）= {:.0f} 秒".format(
        all_model["base rate"], df["predict_lag_sec"].median()))

    card = _load_model_card(args.model_dir)
    if card is not None:
        v = card.get("valid", {})
        a = card.get("alert", {})
        v_days = v.get("days", [])
        v_range = " ~ ".join(v_days) if v_days else "—"
        print()
        print("對照：上線前驗證集（模型 {}，驗證期 {}）：".format(card.get("version", "—"), v_range))
        print("  PR-AUC          = {:.3f}（實測差 {:+.3f}）".format(
            v.get("pr_auc", 0.0), all_model["PR-AUC"] - v.get("pr_auc", 0.0)))
        print("  recall@P70      = {:.3f}（實測差 {:+.3f}）".format(
            v.get("recall_p70", 0.0), all_model["recall@P70"] - v.get("recall_p70", 0.0)))
        print("  目標亮燈精確率  = {:.1%}（門檻 prob >= {:.3f}；實測差 {:+.1%}）".format(
            a.get("precision_target", 0.7), a.get("score_threshold", 0.0),
            all_alert["實際精確率"] - a.get("precision_target", 0.7)))

    # --- 1. 主目標成績單（<= 1）---
    print()
    print("=== 1. 主目標成績單：30 分鐘後可借 <= 1 ===")
    _print_table(
        sc_le1,
        int_cols=("樣本數",),
        float3_cols=("base rate", "PR-AUC", "recall@P60", "recall@P70", "recall@P80"),
    )

    # --- 2. 實際亮燈警告表現 ---
    print()
    print("=== 2. 網頁實際亮燈警告（alert=True）vs 直接照抄現在（bikes <= 1）===")
    _print_table(
        al[["時段", "做法", "樣本數", "base rate", "亮燈率", "實際精確率", "實際召回率", "TP", "FP", "FN"]],
        int_cols=("樣本數", "TP", "FP", "FN"),
        pct_cols=("base rate", "亮燈率", "實際精確率", "實際召回率"),
    )

    # --- 3. 輔助指標（<= 0）---
    print()
    print("=== 3. 輔助指標：30 分鐘後可借 <= 0（完全沒車，用同一個上線模型機率排序）===")
    _print_table(
        sc_le0,
        int_cols=("樣本數",),
        float3_cols=("base rate", "PR-AUC", "recall@P60", "recall@P70", "recall@P80"),
    )

    # --- 4. 逐日成績趨勢 ---
    print()
    print("=== 4. 逐日成績趨勢（<= 1）===")
    _print_table(
        daily,
        int_cols=("樣本數",),
        pct_cols=("發生率", "亮燈率", "亮燈精確率", "亮燈召回率"),
        float3_cols=("維持現狀 PR-AUC", "模型 PR-AUC", "recall@P70"),
        signed3_cols=("PR-AUC 領先",),
    )

    if not args.no_save:
        os.makedirs(args.out_dir, exist_ok=True)
        sc_le1.to_csv(os.path.join(args.out_dir, "scorecard_le1.csv"), index=False)
        sc_le0.to_csv(os.path.join(args.out_dir, "scorecard_le0.csv"), index=False)
        al.to_csv(os.path.join(args.out_dir, "alert_scorecard.csv"), index=False)
        daily.to_csv(os.path.join(args.out_dir, "daily_online.csv"), index=False)
        print()
        print("成績單已存到 {}".format(args.out_dir))


if __name__ == "__main__":
    main()
