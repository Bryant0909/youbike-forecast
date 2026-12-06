# 🚲 YouBike Forecast（YouBike 站點借還預測）

> 預測某個 YouBike 站點 30 分鐘後會不會「借不到車」或「還不了車」。

🔗 **網頁：[大安借還預報](https://bryant0909.github.io/youbike-forecast/)** —— 大安區與臺大校區每一站 30 分鐘後借不到車／滿站還不了車的機率，每 5 分鐘更新

## 目標

- **第一個成果**：持續收集台北 YouBike 即時資料
- **最終目標**：預測模型 + 網頁或 LINE Bot，並公開**上線後的真實準確率**

## 路線圖

| 階段 | 內容 | 產出 |
|---|---|---|
| 0 | 資料收集程式，每 5 分鐘抓一次 | `scripts/collect.py` 持續運作 |
| 1 | 探索性分析（EDA） | 哪些站最常空、尖峰時段在哪 |
| 2 | Baseline：「維持現狀」、「歷史同時段平均」 | 評估基準 |
| 3 | ML 模型（LightGBM）+ 天氣、假日、時段特徵 | 模型 + 誤差分析 |
| 4 | 上線：網頁或 LINE Bot | 可以實際使用 |
| 5 | 追蹤真實準確率、寫失敗案例 | 報告 |

## 換電腦 / 重新安裝

看 [`SETUP.md`](SETUP.md) —— 從全新電腦把整個專案（含累積的資料）還原的完整步驟。

## 專案結構

```
SETUP.md       換電腦時怎麼還原
.github/       GitHub Actions 排程（收集、壓縮、監控）
scripts/       資料收集（YouBike／天氣）、壓縮、覆蓋率檢查、每月備份、
               跑 baseline、訓練模型（train_model.py）、特徵組實驗（ablation.py）、
               上線模型訓練（train_production.py）、上線預測（predict.py）、
               上線追蹤成績單（eval_online.py）、校正與衰退檢查（eval_calibration.py）、
               v2 四段特徵評測（eval_v2_experiment.py）
src/youbike/   資料載入（data.py、weather.py）、標籤與切分（dataset.py）、
               評估指標（evaluate.py）、baseline（baselines.py）、
               特徵（features.py、neighbors.py、dock_features.py、calendar_tw.py、citywide.py）、模型（model.py）、
               上線用的特徵與計數表（online.py、daily_low.py）、
               上線對答案與評估（predictions.py、online_eval.py）
models/        上線用的借車／滿站模型與身分證（model_card.json、model_card_dock.json）
site/          網頁（GitHub Pages）
tests/         特徵「不偷看未來」、線上 = 離線等檢查（python -m pytest tests/）
pyproject.toml  讓 import youbike 能用（pip install -e .）
data/raw/      原始資料（不上傳 GitHub）
notebooks/     EDA、推測驗證、模型分析
docs/          設計決策
AI_LOG.md      AI 協作紀錄
```

## 自動化（全部跑在 GitHub Actions 上）

| 排程（台北時間） | 做什麼 | 程式 |
|---|---|---|
| 每 5 分鐘（外部服務 cron-job.org 觸發） | 抓一次全台北 1808 站的即時資料，存成 Parquet | `scripts/collect.py` |
| 每 5 分鐘（同上） | 抓一次中央氣象署自動氣象站觀測（每 10 分鐘更新，重複的會跳過） | `scripts/collect_weather.py` |
| 每天 03:00 | 把前一天的小檔壓成日檔（YouBike 小 7 倍、天氣小 6 倍） | `scripts/compact.py` |
| 每天 03:30 | 檢查覆蓋率／空隙／尖峰時段／天氣，不足就自動開 Issue 通知 | `scripts/check_coverage.py` |
| 每月 2 號 14:00 | 上個月的資料備份到 [Release](https://github.com/Bryant0909/youbike-forecast/releases)，核對後把 data 分支瘦身 | `scripts/backup_month.py`、`scripts/slim_data_branch.sh` |

> 為什麼收集要靠外部服務觸發？GitHub 內建排程對這個 repo 極不可靠（實測 7.5 小時只觸發 1 次），
> 詳見 [`docs/DECISIONS.md`](docs/DECISIONS.md)。

資料存在 [`data` 分支](https://github.com/Bryant0909/youbike-forecast/tree/data)，
程式和資料的 commit 歷史完全分開。

## 狀態

✅ **階段 0 ~ 7 全部完成**，系統持續每 5 分鐘自動收集資料與更新借車／滿站雙預測（資料自 2026-09-30 累積至今）

**phase 0：資料收集** ✅
- [x] 0-1 確認 data.taipei YouBike 2.0 即時 API 可用（1808 站）
- [x] 0-2 建立 GitHub public repo
- [x] 0-3 `scripts/collect.py` 收集程式
- [x] 0-4 GitHub Actions 每 5 分鐘收集（`.github/workflows/collect.yml`）
- [x] 0-5 每日壓縮 288 個小檔成一個日檔（`scripts/compact.py`，實測小 7 倍）
- [x] 0-6 每日覆蓋率檢查，不足就自動開 Issue（`scripts/check_coverage.py`）
- [x] 0-7 天氣資料收集（中央氣象署自動氣象站，每 10 分鐘）
- [x] 0-8 改由外部服務每 5 分鐘觸發（換上線後 19 小時 229 次全部成功、零漏收）
- [x] 每月備份到 GitHub Release + data 分支瘦身（`.github/workflows/backup.yml`）

**phase 1：探索性分析** ✅
- [x] 1-1 資料載入層（`src/youbike/data.py`）
- [x] 1-2 資料健全性檢查（`scripts/data_health.py`）
- [x] 1-3 EDA：哪些站最常空、尖峰時段在哪（[`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)，10/1~10/18）
  - 建模範圍改成「大安區 + 臺大公館校區」（API 把臺大校園另列一區，只看大安區會把校園切成兩半）
  - 最重要的發現：大安區早上 10 點最難借、校區晚上 10 點最難借，兩區節奏相反
- [x] 1-4 驗證 EDA 的兩個推測（[`notebooks/02_hypotheses.ipynb`](notebooks/02_hypotheses.ipynb)）：半夜有調度車補車（大致確認）；10/13 那週少車是全市性的

**phase 2：Baseline**
- [x] 2-1 建標籤（30 分鐘後的答案；附近沒資料就跳過，不刪原始資料）
- [x] 2-2 照時間切資料（交界處 purge，避免偷看未來）
- [x] 2-3 評估指標：PR-AUC、固定精確率下的召回率
- [x] 2-4 Baseline ①「維持現狀」
- [x] 2-5 Baseline ②「歷史同時段平均」（`python scripts/run_baselines.py`）
- [x] 2-6 用 4 週資料重跑、定案預測目標：**30 分鐘後可借 <= 1**（測試期發生率 22%；維持現狀 PR-AUC 0.643、歷史同時段平均 0.572）

**phase 3：第一個模型（LightGBM）** ✅ —— 分析在 [`notebooks/03_model.ipynb`](notebooks/03_model.ipynb)
- [x] 3-1 安裝 LightGBM、scikit-learn
- [x] 3-2 ~ 3-6 特徵（`src/youbike/features.py`）：這一站自己的狀態、日曆與國定假日、站的類型、全台北總數、天氣；
  `tests/test_features.py` 用「刪掉未來重算、特徵必須不變」檢查不偷看未來
- [x] 3-7 LightGBM 跟 baseline 同一張成績單（`python scripts/train_model.py`）
- [x] 3-8 三段測試期都贏（`--folds`）；固定精確率的指標定案 recall@P70
- [x] 3-9 特徵組實驗（`scripts/ablation.py`）與錯誤分析
- [x] 3-10 文件與成果網頁

| 測試期 PR-AUC（<= 1，三段平均） | 全天 | 尖峰 | 大安區 | 校區 |
|---|---|---|---|---|
| ① 維持現狀 | 0.648 | 0.566 | 0.547 | 0.802 |
| ② 歷史同時段平均 | 0.553 | 0.538 | 0.422 | 0.706 |
| **③ LightGBM** | **0.780** | **0.697** | **0.668** | **0.893** |

在「說會沒車時，10 次至少對 7 次」的前提下，LightGBM 能提前抓到約 **72%** 的借不到（維持現狀 38%）。

**phase 4：上線（網頁）** ✅ —— [bryant0909.github.io/youbike-forecast](https://bryant0909.github.io/youbike-forecast/)（2026-11-22 上線）
- [x] 4-1 架構：GitHub Pages 網頁 + 預測跑在收集的同一個 job + 網頁直接讀 data 分支上的預測檔
- [x] 4-2 線上特徵（`src/youbike/online.py`）：重用離線的 `build_features()`，`tests/test_online.py` 保證線上 = 離線
- [x] 4-3 站的歷史計數表（`src/youbike/daily_low.py`）：每天補一次，預測時查表
- [x] 4-4 上線模型（`python scripts/train_production.py`）：兩階段訓練，模型與 `model_card.json` 放 `models/`
- [x] 4-5 上線預測（`scripts/predict.py`）：輸出 `predictions/latest.json` 與每次的預測紀錄
- [x] 4-6 接進 `collect.yml`；每日覆蓋率檢查會盯「有預測的時刻佔幾成」
- [x] 4-7 網頁（`site/`）：地圖、清單、搜尋、資料過舊警告
- [x] 4-8 上線檢查與文件

上線之後的流程：

```
cron-job.org 每 5 分鐘 → collect.yml：收集 → predict.py → 推回 data 分支
                                              ├─ predictions/latest.json ← 網頁每 2.5 分鐘讀一次
                                              └─ predictions/<日期>/…     ← 之後對答案算真實準確率（phase 5）
```

**phase 5：追蹤上線真實準確率與失敗案例** ✅ —— 完整報告在 [`notebooks/04_online_review.ipynb`](notebooks/04_online_review.ipynb)（2026-11-22 ~ 12-05，14 天、1,094,427 筆實測）
- [x] 5-1 上線預測對答案模組（`src/youbike/predictions.py`）：沿用 `make_labels()` 規則（±2.5 分鐘）、自動跨午夜讀隔天快照，整體配對率 99.44%
- [x] 5-2 上線真實成績單（`src/youbike/online_eval.py`、`scripts/eval_online.py`）：全天／尖峰／大安區／校區／逐日與實際亮燈表現
- [x] 5-3 機率校正與衰退檢查（`scripts/eval_calibration.py`）：全天 ECE 0.009；網頁綠燈僅 3.4% 借不到、黃燈 33.6%、紅燈 73.2%；第 1 週 vs 第 2 週平日領先維持現狀幅度從 +0.153 擴大到 +0.162，無衰退跡象
- [x] 5-4 失敗案例分析（[`notebooks/04_online_review.ipynb`](notebooks/04_online_review.ipynb)）：279 站贏 278 站（含冷啟動新站「臺科大側門」PR-AUC 0.874）；拆解「通勤／下課潮突然被借光」與「深夜調度車補車／清車」四大真實軌跡
- [x] 5-5 文件與網頁說明區更新

| 上線兩週實測（<= 1，11/22 ~ 12/05） | 全天 PR-AUC | recall@P70 | 亮燈精確率 | 亮燈召回率 |
|---|---:|---:|---:|---:|
| ① 維持現狀（直接照抄 `<= 1`） | 0.616 | 0.335 | 66.1% | 66.0% |
| **② 上線模型（LightGBM）** | **0.771** | **0.697** | **73.2%** | **64.5%** |

**phase 6：模型 v2 特徵改進（大安區＋臺大校區做深）** ✅ —— 針對 phase 5-4 失敗案例新增 4 組共 12 個特徵（總計 47 特徵）
- [x] 6-1 建立 62 天四段 walk-forward 評測基準（`scripts/eval_v2_experiment.py`）
- [x] 6-2 空間外溢特徵（`src/youbike/neighbors.py`）：半徑 400m 反距離加權鄰近站填滿率、空站比例、均車數、近 15 分鐘變化與最近鄰車數
- [x] 6-3 借出速率／預估歸零時間（`dynamics`）與新站冷啟動貝氏平滑（`coldstart`：`low_rate_slot_smooth`）
- [x] 6-4 臺大下課節次特徵（`ntu_bell`）與 7 組（6 組累加 + 1 組不含 `coldstart` 對照）× 4 段消融評測
- [x] 6-5 重訓 v2 上線模型（版本 `2026-12-05`，745 棵樹，468.7 萬筆，驗證集 PR-AUC 0.769／recall@P70 0.699），真實資料驗證線上＝離線且 `predict.py` 5.9 秒跑完

| 四段 walk-forward 平均（62 天，<= 1） | 全天 PR-AUC | 全天 R@P70 | 尖峰 R@P70 | 大安 R@P70 | 突然借光 PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| v1（35 特徵） | 0.7745 | 0.7020 | 0.5008 | 0.4884 | 0.4436 | 0.0805 |
| **v2（47 特徵）** | **0.7781** | **0.7086** | **0.5145** | **0.4971** | **0.4515** | **0.0797** |

**phase 7：滿站「還不了車」預測 ＋ 網頁美化與互動窗格升級** ✅
- [x] 7-1 滿站目標與專屬特徵（`src/youbike/dataset.py`、`src/youbike/dock_features.py`、`src/youbike/daily_low.py`）：重用借車模型 47 個基礎特徵，另加 9 個嚴格因果空位／滿站鏡像特徵（共 56 特徵：`docks_diff15`、`min_since_full`、`est_min_to_full`、`est_docks_30m_linear`、`nbr_full_frac`、`nbr_nearest_docks`、`full_rate_all`、`full_rate_slot`、`full_rate_slot_smooth`），並新增滿站每日計數表 `profiles/daily_full.parquet`
- [x] 7-2 滿站正式模型訓練（`scripts/train_production.py --target docks`）：輸出 `models/lgbm_dock_le1.txt`（739 棵樹、5.0 MB）與 `models/model_card_dock.json`（版本 `2026-12-05`），驗證集 PR-AUC **0.630**（維持現狀 0.421，領先 +0.209）、recall@P70 **0.378**（維持現狀 0.000）、門檻 0.532；以未見的 `2026-12-06`（00:04~16:19，5.36 萬筆）前瞻實測 PR-AUC 達 **0.700**（維持現狀 0.520）、紅燈精確率 **77.2%**、綠燈可還率 **99.0%**
- [x] 7-3 雙模型線上管線整合（`scripts/predict.py`、`scripts/compact.py`、`scripts/backup_month.py`）：維持舊 `predictions/` 7 欄結構零變動，滿站預測紀錄獨立存 `predictions_dock/` 並納入每日壓縮與每月備份；`predictions/latest.json` 同時輸出借車與滿站預測；真實資料驗證 56 欄特徵線上＝離線零誤差
- [x] 7-4 網頁全面美化與互動升級（`site/`，純靜態 HTML/CSS/JS）：新增「我要借車／我要還車」雙模式切換、手動深淺色主題、可點選三色風險快篩、兩區即時對比與高風險前 5 站快顯晶片、站點詳情抽屜（雙色車位條、30 分鐘變化、借還雙風險、附近 400m 推薦替代站、Google Maps 導航、常用站 `⭐` 收藏）

| 滿站模型（30 分鐘後可還空位 <= 1） | 驗證期（12/02~12/05）PR-AUC | 驗證期 recall@P70 | 12/06 未見資料前瞻 PR-AUC | 12/06 紅燈精確率 |
|---|---:|---:|---:|---:|
| ① 維持現狀（`-docks_available`） | 0.421 | 0.000 | 0.520 | — |
| **② LightGBM（56 特徵）** | **0.630** | **0.378** | **0.700** | **77.2%** |

**每月重新訓練模型**：`python scripts/train_production.py`（借車）與 `python scripts/train_production.py --target docks`（滿站），確認 `models/model_card.json` 與 `models/model_card_dock.json` 的驗證分數合理後開 PR 合併；
合併後下一次收集就會用新模型。程式改了特徵卻沒重訓的話，預測會直接停下來（不會用錯的特徵亂猜）。

資料收集中：[`data` 分支](https://github.com/Bryant0909/youbike-forecast/tree/data)
· [執行紀錄](https://github.com/Bryant0909/youbike-forecast/actions)
