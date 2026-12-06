"""
phase 4-5 / phase 7：上線預測 —— 每 5 分鐘收集完資料之後跑一次。

做的事：
    1. 把「昨天」補進站的歷史計數表（profiles/daily_low.parquet，若有滿站模型也補 daily_full.parquet）
    2. 讀最近幾天的資料，算出「最新一刻」每一站的基礎 47 特徵（youbike.online，跟訓練時同一套算法）
    3. 用 models/ 裡的模型預測每一站：
         - 30 分鐘後「借不到車（可借 <= 1）」的機率（lgbm_le1.txt）
         - 30 分鐘後「還不了車（空位 <= 1）」的機率（lgbm_dock_le1.txt，若存在）
    4. 寫出檔案到資料資料夾（GitHub Actions 上就是 data 分支）：
         predictions/latest.json                     網頁讀的：每站借／還機率、現在車數空位、更新時間
         predictions/stations.json                   網頁讀的：站名、行政區、經緯度（內容有變才重寫）
         predictions/<日期>/<資料時間>.parquet         每次借車預測的紀錄（phase 5 對答案用）
         predictions_dock/<日期>/<資料時間>.parquet    每次滿站預測的紀錄（phase 7 對答案用）

同一個資料時刻已經預測過就跳過（收集那次沒有抓到新資料時會這樣），
所以重複執行也不會產生重複的紀錄。

用法：
    python scripts/predict.py                                  # 讀 data-branch/（或 YOUBIKE_DATA_DIR）
    python scripts/predict.py --data-dir "$GITHUB_WORKSPACE/data-branch"
"""

import argparse
import datetime
import json
import os
import time

import pandas as pd

from youbike.daily_low import update_daily_full, update_daily_low
from youbike.data import REPO_ROOT, default_data_dir
from youbike.dock_features import add_dock_features, dock_feature_columns
from youbike.features import feature_columns
from youbike.model import to_matrix
from youbike.online import latest_features, load_online_inputs

MODEL_DIR = os.path.join(REPO_ROOT, "models")
TAIPEI = "Asia/Taipei"


def load_model(model_dir, card_name="model_card.json", expected_features=None):
    """讀模型和它的身分證，並確認特徵清單跟現在的程式一致。"""
    import lightgbm as lgb

    expected = feature_columns() if expected_features is None else expected_features
    with open(os.path.join(model_dir, card_name), encoding="utf-8") as f:
        card = json.load(f)
    if card["features"] != expected:
        # 程式改了特徵、但模型還是舊的 -> 特徵對不上，預測會是錯的。寧可停下來。
        raise SystemExit("{} 的特徵清單跟程式不一致：請重新跑 scripts/train_production.py".format(card_name))
    booster = lgb.Booster(model_file=os.path.join(model_dir, card["model_file"]))
    return booster, card


def load_dock_model_if_present(model_dir):
    """若 models/model_card_dock.json 存在，載入滿站模型；否則回傳 (None, None)。"""
    card_path = os.path.join(model_dir, "model_card_dock.json")
    if not os.path.isfile(card_path):
        return None, None
    return load_model(model_dir, card_name="model_card_dock.json",
                      expected_features=dock_feature_columns())


def write_json(path, obj):
    # 先寫暫存檔再改名：網頁不會讀到寫到一半的檔案
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description="用最新的資料預測每一站 30 分鐘後會不會借不到車／還不了車")
    ap.add_argument("--data-dir", default=None, help="資料資料夾（預設 data-branch/ 或 YOUBIKE_DATA_DIR）")
    ap.add_argument("--model-dir", default=MODEL_DIR)
    args = ap.parse_args()
    data_dir = args.data_dir or default_data_dir()
    t0 = time.time()

    booster, card = load_model(args.model_dir)
    dock_booster, dock_card = load_dock_model_if_present(args.model_dir)

    # 1. 站的歷史計數表：補上還沒算的日子
    daily_low, added = update_daily_low(data_dir, verbose=True)
    daily_full, added_full = (
        update_daily_full(data_dir, verbose=True) if dock_booster is not None else (None, [])
    )

    # 2. 最新一刻的特徵
    inputs = load_online_inputs(data_dir)
    X = latest_features(inputs["history"], inputs["stations"], inputs["citywide"],
                        inputs["weather"], daily_low)
    t = X["src_time"].iloc[0]
    t_local = t.tz_convert(TAIPEI)

    log_dir = os.path.join(data_dir, "predictions", t_local.strftime("%Y-%m-%d"))
    log_path = os.path.join(log_dir, t_local.strftime("%Y%m%dT%H%M%S") + ".parquet")
    if os.path.exists(log_path):
        print("{} 這一刻已經預測過了，跳過".format(t_local.strftime("%Y-%m-%d %H:%M:%S")))
        return

    # 3. 預測（借不到車 + 滿站還不了車）
    prob = booster.predict(to_matrix(X, card["features"]))
    thr = card["alert"]["score_threshold"]
    X["prob"] = prob.astype("float32")
    X["alert"] = X["prob"] >= thr

    now = datetime.datetime.now(datetime.timezone.utc)
    now_ts = pd.Timestamp(now).tz_convert("UTC").as_unit("ms")

    has_dock = dock_booster is not None
    if has_dock:
        X_dock = add_dock_features(X, inputs["history"], stations=inputs["stations"], daily_full=daily_full)
        dock_thr = dock_card["alert"]["score_threshold"]
        dock_prob = dock_booster.predict(to_matrix(X_dock, dock_card["features"])).astype("float32")
        X["docks_lag30"] = X_dock["docks_lag30"].to_numpy()
        X["prob_full"] = dock_prob
        X["alert_full"] = X["prob_full"] >= dock_thr

        dock_log_dir = os.path.join(data_dir, "predictions_dock", t_local.strftime("%Y-%m-%d"))
        dock_log_path = os.path.join(dock_log_dir, t_local.strftime("%Y%m%dT%H%M%S") + ".parquet")
        dock_log = pd.DataFrame({
            "station_id": X["station_id"].astype(str),
            "src_time": X["src_time"],
            "docks_available": X["docks_available"].astype("int16"),
            "prob": X["prob_full"],
            "alert": X["alert_full"],
            "model_version": dock_card["version"],
            "predicted_at": now_ts,
        })
        os.makedirs(dock_log_dir, exist_ok=True)
        dock_log.to_parquet(dock_log_path, index=False)

    # 4a. 借車預測紀錄（phase 5 對答案用）。欄位維持跟 compact.py 的 predictions 規格一致
    log = pd.DataFrame({
        "station_id": X["station_id"].astype(str),
        "src_time": X["src_time"],
        "bikes_available": X["bikes_available"].astype("int16"),
        "prob": X["prob"],
        "alert": X["alert"],
        "model_version": card["version"],
        "predicted_at": now_ts,
    })
    os.makedirs(log_dir, exist_ok=True)
    log.to_parquet(log_path, index=False)

    # 4b. 網頁讀的站點資料（站名、位置）：內容有變才重寫
    st = inputs["stations"].drop_duplicates(subset=["station_id"], keep="first").set_index("station_id")
    meta = [{
        "id": sid,
        "name": str(st.loc[sid, "name"]).replace("YouBike2.0_", ""),
        "district": st.loc[sid, "district"],
        "lat": round(float(st.loc[sid, "lat"]), 5),
        "lon": round(float(st.loc[sid, "lon"]), 5),
    } for sid in sorted(X["station_id"])]
    meta_path = os.path.join(data_dir, "predictions", "stations.json")
    old = None
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f)
    if old != meta:
        write_json(meta_path, meta)

    # 4c. 網頁讀的最新預測：同時放借不到車與滿站還不了車
    rows = []
    for r in X.sort_values("prob", ascending=False).itertuples():
        item = {
            "id": r.station_id,
            "bikes": int(r.bikes_available),
            "docks": int(r.docks_available),
            "bikes_30m_ago": None if pd.isna(r.bikes_lag30) else int(r.bikes_lag30),
            "prob": round(float(r.prob), 3),
            "alert": bool(r.alert),
        }
        if has_dock:
            item["docks_30m_ago"] = None if pd.isna(r.docks_lag30) else int(r.docks_lag30)
            item["prob_full"] = round(float(r.prob_full), 3)
            item["alert_full"] = bool(r.alert_full)
        rows.append(item)

    payload = {
        "data_time": t_local.isoformat(),
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "horizon_min": card["horizon_min"],
        "target": card["target"],
        "model": {
            "version": card["version"],
            "trained_through": card["data"]["end"],
            "valid_pr_auc": round(card["valid"]["pr_auc"], 3),
            "valid_recall_p70": round(card["valid"]["recall_p70"], 3),
            "valid_days": card["valid"].get("days"),
            "alert_threshold": round(thr, 3),
            "alert_precision": card["alert"]["precision_target"],
        },
        "stations": rows,
    }
    if has_dock:
        payload["dock_model"] = {
            "version": dock_card["version"],
            "trained_through": dock_card["data"]["end"],
            "target": dock_card["target"],
            "valid_pr_auc": round(dock_card["valid"]["pr_auc"], 3),
            "valid_recall_p70": round(dock_card["valid"]["recall_p70"], 3),
            "valid_days": dock_card["valid"].get("days"),
            "alert_threshold": round(dock_card["alert"]["score_threshold"], 3),
            "alert_precision": dock_card["alert"]["precision_target"],
        }
    write_json(os.path.join(data_dir, "predictions", "latest.json"), payload)

    n_alert = int(X["alert"].sum())
    dock_msg = ""
    if has_dock:
        dock_msg = "、滿站警告 {} 站（滿站表補 {} 天）".format(int(X["alert_full"].sum()), len(added_full))
    print("預測完成：資料時間 {}、{} 站、借車警告 {} 站{}；計數表補了 {} 天；花了 {:.1f} 秒".format(
        t_local.strftime("%Y-%m-%d %H:%M:%S"), len(X), n_alert, dock_msg, len(added), time.time() - t0))


if __name__ == "__main__":
    main()
