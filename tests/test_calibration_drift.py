"""
phase 5-3：機率校正與模型衰退檢查（online_eval.py + scripts/eval_calibration.py）的測試。

驗證重點：
  1. calibration_table() 與 calibration_metrics() 手算核對（含 0.0、0.1、1.0 邊界值）
  2. Brier Score 與 scikit-learn 的 brier_score_loss 完全一致
  3. website_tier_table() 與 site/app.js 的三級燈號規則完全對齊（含 prob == 0.20 邊界）
  4. weekly_drift()（全週 vs 只比平日）、daily_drift() 與 drift_slope() 手算斜率驗證
  5. 空表與樣本不足（< 2 天）的邊界保護
  6. scripts/eval_calibration.py 端到端執行（輸出 5 份 CSV、--no-save 不寫檔）
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss

from test_predictions import _make_pred_row, _make_snap_row, _write_fake_repo
from youbike.online_eval import (
    calibration_metrics,
    calibration_summary,
    calibration_table,
    daily_drift,
    drift_slope,
    website_tier_table,
    weekly_drift,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# 1. 手算驗證 calibration_table 與 calibration_metrics（含邊界 0.0, 0.1, 1.0）
# ---------------------------------------------------------------------------

def test_calibration_by_hand_and_sklearn():
    # 刻意包含 0.0（第 0 格）、0.1（第 1 格左邊界）、1.0（最後一格右邊界）
    df = pd.DataFrame({
        "prob": [0.00, 0.06, 0.10, 0.14, 0.80, 1.00],
        "y":    [False, False, False, True, True, True],
    })

    tbl = calibration_table(df, n_bins=10)
    # 應該只有 3 個非空格：[0%, 10%), [10%, 20%), [80%, 90%), [90%, 100%] -> 其實 0.80 和 1.00 不同格，共 4 格！
    assert list(tbl["區間"]) == ["[0%, 10%)", "[10%, 20%)", "[80%, 90%)", "[90%, 100%]"]
    assert list(tbl["樣本數"]) == [2, 2, 1, 1]
    assert tbl["佔比"].sum() == pytest.approx(1.0)

    # 逐格手算檢查：
    # [0%, 10%):  pred_mean=0.03, actual=0.00, bias=+0.03
    # [10%, 20%): pred_mean=0.12, actual=0.50, bias=-0.38
    # [80%, 90%): pred_mean=0.80, actual=1.00, bias=-0.20
    # [90%, 100%]:pred_mean=1.00, actual=1.00, bias= 0.00
    assert tbl["平均預測機率"].tolist() == pytest.approx([0.03, 0.12, 0.80, 1.00])
    assert tbl["實際發生率"].tolist() == pytest.approx([0.0, 0.5, 1.0, 1.0])
    assert tbl["偏差"].tolist() == pytest.approx([0.03, -0.38, -0.20, 0.00])

    # ECE 手算：(2/6)*0.03 + (2/6)*0.38 + (1/6)*0.20 + (1/6)*0.00 = (0.06 + 0.76 + 0.20) / 6 = 1.02 / 6 = 0.17
    m = calibration_metrics(df["y"], df["prob"], n_bins=10)
    assert m["ECE"] == pytest.approx(1.02 / 6)
    assert m["平均預測機率"] == pytest.approx(np.mean(df["prob"]))
    assert m["實際發生率"] == pytest.approx(0.5)
    assert m["整體偏差"] == pytest.approx(np.mean(df["prob"]) - 0.5)

    # Brier Score 跟 sklearn 完全一致
    expected_brier = brier_score_loss(df["y"].astype(int), df["prob"])
    assert m["Brier"] == pytest.approx(expected_brier, abs=1e-12)
    # base_rate=0.5 -> brier_ref = 0.25 -> BSS = 1 - brier / 0.25
    assert m["Brier Skill"] == pytest.approx(1.0 - expected_brier / 0.25, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. 網頁三級燈號表（與 site/app.js 規則完全一致）
# ---------------------------------------------------------------------------

def test_website_tier_table_boundaries():
    df = pd.DataFrame({
        "prob":  [0.05, 0.199, 0.20, 0.45, 0.46, 0.90],
        "alert": [False, False, False, False, True, True],
        "y":     [False, False, False, True, True, True],
    })
    tiers = website_tier_table(df, mid_prob=0.2)
    assert len(tiers) == 3
    assert list(tiers["樣本數"]) == [2, 2, 2]          # 綠 2、黃 2（含 0.20）、紅 2
    assert tiers["佔比"].sum() == pytest.approx(1.0)
    assert list(tiers["實際發生率"]) == pytest.approx([0.0, 0.5, 1.0])


# ---------------------------------------------------------------------------
# 3. 每週／逐日衰退與斜率驗證（含平日 vs 週末排除）
# ---------------------------------------------------------------------------

def _make_two_week_df():
    """
    建立橫跨兩週的資料：
      - 第 1 週：2026-11-22（週日，休）、2026-11-23（週一）、2026-11-25（週三）
      - 第 2 週：2026-11-29（週日，休）、2026-11-30（週一）、2026-12-02（週三）
    刻意讓第 2 週的 prob 稍微變差，確認 weekly_drift 與 drift_slope 抓得到變化。
    """
    specs = [
        # (date, prob_pos, prob_neg)
        ("2026-11-22", 0.70, 0.20),   # 週日（day 1）
        ("2026-11-23", 0.90, 0.10),   # 週一（day 2）
        ("2026-11-25", 0.85, 0.15),   # 週三（day 4）
        ("2026-11-29", 0.65, 0.25),   # 週日（day 8）
        ("2026-11-30", 0.80, 0.20),   # 週一（day 9）
        ("2026-12-02", 0.75, 0.25),   # 週三（day 11）
    ]
    rows = []
    for d, p_pos, p_neg in specs:
        for sid, dist, bikes, future, p in (
            ("S1", "大安區", 1, 0, p_pos),
            ("S2", "臺大公館校區", 5, 4, p_neg),
        ):
            t = pd.Timestamp(d + " 09:00:00", tz="Asia/Taipei").tz_convert("UTC")
            rows.append({
                "station_id": sid,
                "district": dist,
                "date": d,
                "src_time": t,
                "target_hour": 9,
                "bikes_available": bikes,
                "bikes_future": future,
                "y": future <= 1,
                "prob": p,
                "alert": p >= 0.5,
                "model_version": "v1",
            })
    return pd.DataFrame(rows)


def test_weekly_daily_drift_and_slope():
    df = _make_two_week_df()

    # 全週對比：第 1 週（3 天）vs 第 2 週（3 天）
    wk_all = weekly_drift(df, weekdays_only=False)
    assert list(wk_all["週次"]) == ["第 1 週", "第 2 週"]
    assert list(wk_all["天數"]) == [3, 3]
    # 第 2 週 ECE 比第 1 週高（預測機率離 0/1 較遠）
    assert wk_all.iloc[1]["ECE"] > wk_all.iloc[0]["ECE"]

    # 只比平日：自動排除 11/22 與 11/29 兩個週日，各剩 2 個平日
    wk_wd = weekly_drift(df, weekdays_only=True)
    assert list(wk_wd["週次"]) == ["第 1 週（平日）", "第 2 週（平日）"]
    assert list(wk_wd["天數"]) == [2, 2]
    assert wk_wd.iloc[0]["日期範圍"] == "2026-11-23 ~ 2026-11-25"
    assert wk_wd.iloc[1]["日期範圍"] == "2026-11-30 ~ 2026-12-02"

    # 逐日追蹤與斜率手算核對：
    # 平日的 ECE：day 2 -> 0.10，day 4 -> 0.15，day 9 -> 0.20，day 11 -> 0.25
    # 注意：(9-2)=7 天增加 0.10，但中間 day 4 與 day 11 的差距同樣是 7 天增加 0.10，
    # 讓我們直接跟 numpy.polyfit 核對 OLS 斜率（每 7 天）
    dy = daily_drift(df)
    assert list(dy["上線第幾天"]) == [1, 2, 4, 8, 9, 11]
    assert list(dy["is_offday"]) == [True, False, False, True, False, False]

    sl = drift_slope(dy, "ECE", weekdays_only=True)
    wd_rows = dy[~dy["is_offday"]]
    expected_per_day = np.polyfit(wd_rows["上線第幾天"], wd_rows["ECE"], 1)[0]
    assert sl == pytest.approx(expected_per_day * 7.0, abs=1e-12)
    assert sl > 0  # ECE 隨時間上升

    # calibration_summary 涵蓋全部 6 個切面
    cs = calibration_summary(df)
    assert set(cs["時段"]) == {"全天", "尖峰", "大安區", "校區", "平日", "放假日"}


# ---------------------------------------------------------------------------
# 4. 邊界保護：空表與樣本不足
# ---------------------------------------------------------------------------

def test_calibration_drift_empty_and_single_day():
    empty = _make_two_week_df().iloc[:0]
    assert calibration_table(empty).empty
    assert calibration_summary(empty).empty
    assert website_tier_table(empty).empty
    assert weekly_drift(empty).empty
    assert daily_drift(empty).empty
    assert drift_slope(daily_drift(empty), "ECE") is None

    # 只有一天 -> 算不出斜率，應回傳 None
    one_day = _make_two_week_df().query("date == '2026-11-23'")
    dy1 = daily_drift(one_day)
    assert drift_slope(dy1, "ECE", weekdays_only=True) is None


# ---------------------------------------------------------------------------
# 5. scripts/eval_calibration.py 端到端執行測試
# ---------------------------------------------------------------------------

def test_eval_calibration_cli_end_to_end(tmp_path):
    data_dir = os.path.join(str(tmp_path), "data")
    out_dir = os.path.join(str(tmp_path), "out")

    snaps = {
        "2026-11-23": pd.DataFrame([
            _make_snap_row("S1", "2026-11-23 09:00:00", bikes=1),
            _make_snap_row("S1", "2026-11-23 09:30:00", bikes=0),
            _make_snap_row("S2", "2026-11-23 09:00:00", bikes=6),
            _make_snap_row("S2", "2026-11-23 09:30:00", bikes=5),
        ]),
        "2026-11-30": pd.DataFrame([
            _make_snap_row("S1", "2026-11-30 09:00:00", bikes=1),
            _make_snap_row("S1", "2026-11-30 09:30:00", bikes=1),
            _make_snap_row("S2", "2026-11-30 09:00:00", bikes=5),
            _make_snap_row("S2", "2026-11-30 09:30:00", bikes=4),
        ]),
    }
    preds = {
        "2026-11-23": pd.DataFrame([
            _make_pred_row("S1", "2026-11-23 09:00:00", bikes=1, prob=0.80, alert=True),
            _make_pred_row("S2", "2026-11-23 09:00:00", bikes=6, prob=0.10, alert=False),
        ]),
        "2026-11-30": pd.DataFrame([
            _make_pred_row("S1", "2026-11-30 09:00:00", bikes=1, prob=0.75, alert=True),
            _make_pred_row("S2", "2026-11-30 09:00:00", bikes=5, prob=0.15, alert=False),
        ]),
    }
    _write_fake_repo(data_dir, snaps, preds)

    script = os.path.join(REPO, "scripts", "eval_calibration.py")
    subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, check=True)

    # --no-save 模式
    r1 = subprocess.run(
        [sys.executable, script, "--data-dir", data_dir, "--out-dir", out_dir,
         "--include-today", "--no-save"],
        capture_output=True, text=True, check=True,
    )
    assert "機率校正分箱表" in r1.stdout
    assert "網頁三級燈號實測" in r1.stdout
    assert "平日每週變化斜率" in r1.stdout
    assert not os.path.exists(out_dir)

    # 預設存檔模式：5 份 CSV 都寫出且非空
    r2 = subprocess.run(
        [sys.executable, script, "--data-dir", data_dir, "--out-dir", out_dir, "--include-today"],
        capture_output=True, text=True, check=True,
    )
    assert "校正與衰退報告已存到" in r2.stdout
    for fname in (
        "calibration_bins.csv",
        "calibration_summary.csv",
        "website_tiers.csv",
        "weekly_drift.csv",
        "daily_drift.csv",
    ):
        fpath = os.path.join(out_dir, fname)
        assert os.path.isfile(fpath), "缺少輸出檔 {}".format(fname)
        assert len(pd.read_csv(fpath)) > 0
