"""
phase 5-2：上線真實成績單（src/youbike/online_eval.py、scripts/eval_online.py）的測試。

驗證重點：
  1. alert_scorecard() 手算精確率、召回率、亮燈率、TP/FP/FN（上線亮燈 vs 直接照抄現在）
  2. online_scorecard() 的 PR-AUC 與 scikit-learn 的 average_precision_score 完全一致
     （同時測主目標 y <= 1 與輔助指標 y_le0 <= 0，含分數同分情況）
  3. daily_scorecard() 逐日分組、平日/放假日標籤、模型版本顯示與領先幅度
  4. 邊界保護：空表、只有單一行政區、全無正樣本、全無亮燈都不會報錯或出現 NaN
  5. scripts/eval_online.py 端到端執行（輸出 4 份 CSV、--no-save 不寫檔、讀 model_card.json 對照）
"""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from test_predictions import _make_pred_row, _make_snap_row, _write_fake_repo
from youbike.online_eval import (
    alert_scorecard,
    daily_scorecard,
    online_scorecard,
    online_subsets,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_outcomes_df():
    """
    手算可驗證的 8 筆上線對答案資料：
      - 2026-11-23（週一，平日）：4 筆（大安區早上尖峰 2 筆、校區晚上非尖峰 2 筆）
      - 2026-11-28（週六，放假日）：4 筆（大安區非尖峰 2 筆、校區傍晚尖峰 2 筆）
    """
    rows = [
        # --- 2026-11-23（週一）---
        # target_hour=9（早上尖峰 8-11）
        dict(station_id="S1", district="大安區", date="2026-11-23",
             src_time="2026-11-23 09:00:00", target_hour=9,
             bikes_available=0, bikes_future=0, prob=0.90, alert=True, model_version="v1"),
        dict(station_id="S1", district="大安區", date="2026-11-23",
             src_time="2026-11-23 09:30:00", target_hour=10,
             bikes_available=2, bikes_future=1, prob=0.60, alert=True, model_version="v1"),
        # target_hour=22（非尖峰）
        dict(station_id="S2", district="臺大公館校區", date="2026-11-23",
             src_time="2026-11-23 21:30:00", target_hour=22,
             bikes_available=1, bikes_future=3, prob=0.50, alert=True, model_version="v1"),
        dict(station_id="S2", district="臺大公館校區", date="2026-11-23",
             src_time="2026-11-23 22:00:00", target_hour=22,
             bikes_available=5, bikes_future=4, prob=0.10, alert=False, model_version="v1"),

        # --- 2026-11-28（週六，放假日）---
        # target_hour=14（非尖峰）
        dict(station_id="S1", district="大安區", date="2026-11-28",
             src_time="2026-11-28 13:30:00", target_hour=14,
             bikes_available=3, bikes_future=1, prob=0.30, alert=False, model_version="v1"),
        dict(station_id="S1", district="大安區", date="2026-11-28",
             src_time="2026-11-28 14:00:00", target_hour=14,
             bikes_available=6, bikes_future=5, prob=0.10, alert=False, model_version="v1"),
        # target_hour=18（傍晚尖峰 17-20）
        dict(station_id="S2", district="臺大公館校區", date="2026-11-28",
             src_time="2026-11-28 17:30:00", target_hour=18,
             bikes_available=1, bikes_future=0, prob=0.80, alert=True, model_version="v2"),
        dict(station_id="S2", district="臺大公館校區", date="2026-11-28",
             src_time="2026-11-28 18:00:00", target_hour=18,
             bikes_available=4, bikes_future=2, prob=0.20, alert=False, model_version="v2"),
    ]
    df = pd.DataFrame(rows)
    df["src_time"] = pd.to_datetime(df["src_time"]).dt.tz_localize("Asia/Taipei").dt.tz_convert("UTC")
    df["y"] = df["bikes_future"] <= 1
    df["y_le0"] = df["bikes_future"] <= 0
    return df


# ---------------------------------------------------------------------------
# 1. 手算驗證 alert_scorecard（上線亮燈 vs 直接照抄現在）
# ---------------------------------------------------------------------------

def test_alert_scorecard_by_hand():
    df = _make_outcomes_df()
    al = alert_scorecard(df, threshold=1)

    # 全天共 8 筆：實際 y=True 有 4 筆（索引 0, 1, 4, 6）
    # 上線亮燈 alert=True 有 4 筆（索引 0, 1, 2, 6）-> TP=3 (0,1,6), FP=1 (2), FN=1 (4)
    #   精確率 = 3/4 = 0.75，召回率 = 3/4 = 0.75，亮燈率 = 4/8 = 0.50
    all_alert = al[(al["時段"] == "全天") & (al["做法"] == "上線亮燈 (alert)")].iloc[0]
    assert all_alert["樣本數"] == 8
    assert all_alert["TP"] == 3 and all_alert["FP"] == 1 and all_alert["FN"] == 1
    assert all_alert["亮燈率"] == pytest.approx(0.5)
    assert all_alert["實際精確率"] == pytest.approx(0.75)
    assert all_alert["實際召回率"] == pytest.approx(0.75)

    # 直接照抄現在（bikes_available <= 1）有 3 筆（索引 0, 2, 6）-> TP=2 (0,6), FP=1 (2), FN=2 (1,4)
    #   精確率 = 2/3，召回率 = 2/4 = 0.50
    all_now = al[(al["時段"] == "全天") & (al["做法"] == "直接照抄現在 (<= 1)")].iloc[0]
    assert all_now["TP"] == 2 and all_now["FP"] == 1 and all_now["FN"] == 2
    assert all_now["實際精確率"] == pytest.approx(2 / 3)
    assert all_now["實際召回率"] == pytest.approx(0.5)

    # 尖峰共 4 筆（索引 0, 1, 6, 7）：實際 y=True 有 3 筆（0, 1, 6）
    # 上線亮燈 3 筆全對 -> TP=3, FP=0, FN=0 -> P=1.0, R=1.0
    peak_alert = al[(al["時段"] == "尖峰") & (al["做法"] == "上線亮燈 (alert)")].iloc[0]
    assert peak_alert["樣本數"] == 4
    assert peak_alert["實際精確率"] == pytest.approx(1.0)
    assert peak_alert["實際召回率"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. online_scorecard 跟 sklearn 的 average_precision_score 交叉比對
# ---------------------------------------------------------------------------

def test_online_scorecard_matches_sklearn():
    df = _make_outcomes_df()

    # 同時驗證主目標 y (<= 1) 與輔助指標 y_le0 (<= 0)
    for target_col in ("y", "y_le0"):
        sc = online_scorecard(df, target_col=target_col)
        subs = online_subsets(df)

        for sub_name, mask in subs.items():
            y_true = df.loc[mask, target_col].to_numpy(dtype=int)
            s_model = df.loc[mask, "prob"].to_numpy(dtype=float)
            s_pers = -df.loc[mask, "bikes_available"].to_numpy(dtype=float)

            row_m = sc[(sc["時段"] == sub_name) & (sc["模型"] == "② 上線模型")].iloc[0]
            row_p = sc[(sc["時段"] == sub_name) & (sc["模型"] == "① 維持現狀")].iloc[0]

            expected_m = average_precision_score(y_true, s_model) if y_true.sum() else 0.0
            expected_p = average_precision_score(y_true, s_pers) if y_true.sum() else 0.0

            assert row_m["PR-AUC"] == pytest.approx(expected_m, abs=1e-12)
            assert row_p["PR-AUC"] == pytest.approx(expected_p, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. daily_scorecard 逐日分組、放假日標籤與模型版本
# ---------------------------------------------------------------------------

def test_daily_scorecard():
    df = _make_outcomes_df()
    daily = daily_scorecard(df, min_precision=0.7)

    assert list(daily["日期"]) == ["2026-11-23", "2026-11-28"]
    assert list(daily["星期"]) == ["一", "六(休)"]
    assert list(daily["模型版本"]) == ["v1", "v1,v2"]

    # 領先幅度必等於 模型 PR-AUC - 維持現狀 PR-AUC
    diff = daily["模型 PR-AUC"] - daily["維持現狀 PR-AUC"]
    assert np.allclose(daily["PR-AUC 領先"], diff)

    # 11/23：y=True 是前 2 筆，alert=True 是前 3 筆 -> 精確率 2/3，召回率 2/2 = 1.0
    d1 = daily.iloc[0]
    assert d1["亮燈精確率"] == pytest.approx(2 / 3)
    assert d1["亮燈召回率"] == pytest.approx(1.0)

    # 11/28：y=True 是索引 4,6（2 筆），alert=True 只有索引 6 -> 精確率 1.0，召回率 0.5
    d2 = daily.iloc[1]
    assert d2["亮燈精確率"] == pytest.approx(1.0)
    assert d2["亮燈召回率"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 4. 邊界保護：空表、單一行政區、全無正樣本、全無亮燈
# ---------------------------------------------------------------------------

def test_edge_cases_no_crash():
    # 空表
    empty = _make_outcomes_df().iloc[:0]
    assert online_scorecard(empty).empty
    assert alert_scorecard(empty).empty
    assert daily_scorecard(empty).empty

    # 只有大安區（校區是空的 -> 應自動略過校區，不報錯）
    daan_only = _make_outcomes_df()
    daan_only = daan_only[daan_only["district"] == "大安區"].copy()
    sc = online_scorecard(daan_only)
    assert "大安區" in set(sc["時段"])
    assert "校區" not in set(sc["時段"])

    # 全部沒發生（y=False）且全部沒亮燈（alert=False）-> 不會除以零或產生 NaN
    all_neg = _make_outcomes_df().copy()
    all_neg["bikes_future"] = 10
    all_neg["y"] = False
    all_neg["y_le0"] = False
    all_neg["alert"] = False
    al = alert_scorecard(all_neg)
    assert not al["實際精確率"].isna().any()
    assert (al["實際精確率"] == 0.0).all()
    assert (al["實際召回率"] == 0.0).all()

    sc_neg = online_scorecard(all_neg)
    assert not sc_neg["PR-AUC"].isna().any()
    assert (sc_neg["PR-AUC"] == 0.0).all()


# ---------------------------------------------------------------------------
# 5. scripts/eval_online.py 端到端執行測試
# ---------------------------------------------------------------------------

def test_eval_online_cli_end_to_end(tmp_path):
    data_dir = os.path.join(str(tmp_path), "data")
    model_dir = os.path.join(str(tmp_path), "models")
    out_dir = os.path.join(str(tmp_path), "out")
    os.makedirs(model_dir)

    # 造兩天的快照與預測（含不同時段與兩區）
    snaps_22 = pd.DataFrame([
        _make_snap_row("S1", "2026-11-22 09:00:00", bikes=1),
        _make_snap_row("S1", "2026-11-22 09:30:00", bikes=0),
        _make_snap_row("S2", "2026-11-22 09:00:00", bikes=5),
        _make_snap_row("S2", "2026-11-22 09:30:00", bikes=4),
        _make_snap_row("S1", "2026-11-22 18:00:00", bikes=2),
        _make_snap_row("S1", "2026-11-22 18:30:00", bikes=1),
        _make_snap_row("S2", "2026-11-22 18:00:00", bikes=3),
        _make_snap_row("S2", "2026-11-22 18:30:00", bikes=6),
    ])
    preds_22 = pd.DataFrame([
        _make_pred_row("S1", "2026-11-22 09:00:00", bikes=1, prob=0.85, alert=True),
        _make_pred_row("S2", "2026-11-22 09:00:00", bikes=5, prob=0.10, alert=False),
        _make_pred_row("S1", "2026-11-22 18:00:00", bikes=2, prob=0.60, alert=True),
        _make_pred_row("S2", "2026-11-22 18:00:00", bikes=3, prob=0.20, alert=False),
    ])
    _write_fake_repo(data_dir, {"2026-11-22": snaps_22}, {"2026-11-22": preds_22})

    card = {
        "version": "2026-11-21",
        "valid": {"days": ["2026-11-18", "2026-11-21"], "pr_auc": 0.749, "recall_p70": 0.659},
        "alert": {"precision_target": 0.7, "score_threshold": 0.456},
    }
    with open(os.path.join(model_dir, "model_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f)

    script = os.path.join(REPO, "scripts", "eval_online.py")
    subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, check=True)

    # (a) --no-save：跑得過、印出摘要與驗證對照、但不建立輸出資料夾
    r1 = subprocess.run(
        [sys.executable, script, "--data-dir", data_dir, "--model-dir", model_dir,
         "--out-dir", out_dir, "--include-today", "--no-save"],
        capture_output=True, text=True, check=True,
    )
    assert "上線真實表現摘要" in r1.stdout
    assert "對照：上線前驗證集" in r1.stdout
    assert "輔助指標" in r1.stdout
    assert not os.path.exists(out_dir)

    # (b) 預設模式：寫出 4 份 CSV 且都非空
    r2 = subprocess.run(
        [sys.executable, script, "--data-dir", data_dir, "--model-dir", model_dir,
         "--out-dir", out_dir, "--include-today"],
        capture_output=True, text=True, check=True,
    )
    assert "成績單已存到" in r2.stdout
    for fname in ("scorecard_le1.csv", "scorecard_le0.csv", "alert_scorecard.csv", "daily_online.csv"):
        fpath = os.path.join(out_dir, fname)
        assert os.path.isfile(fpath), "缺少輸出檔 {}".format(fname)
        assert len(pd.read_csv(fpath)) > 0
