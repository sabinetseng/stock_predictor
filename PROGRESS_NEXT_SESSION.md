# 專案進度（給下次開機的 Cline 看）

> 更新時間：**2026-09-30 下午段落**（新增 8 個純外資特徵；**仍在 `local-enhance`，未 push**）。
> 先前段落（看板顯示盲測區、2026-09-29 里程碑）的內容在 `CHANGELOG.md` 與本檔下方都保留，未刪除。
> GitHub main 是求職展示版，**凍結不動、不 push**（需求方已再次確認）。

## 〇、2026-09-30 下午段落（純外資籌碼特徵）— 最新狀態

- **測試現在是綠的**：`./run_tests.sh` → ✅ **50 passed**（34 → 50，含 Django check）。
- 新增 8 個「純外資」籌碼特徵（外資與投信分開），**全部平移一個交易日**
  以避免 look-ahead；詳見 `CHANGELOG.md` 最上方一節與 `SPEC.md` 變更記錄 4 筆。
- **本機 `db.sqlite3` 已有真實資料**（股票 2330）：特徵 2,123 筆、標籤 4,206 筆。
  `build_features 2330` 與 `train_model ... --model-version v-foreign` 都已實際跑過，
  8 個新特徵確認進入模型、358 筆全有值。
- ⚠ **重要待辦 1：模型目前只用 26 個特徵，不是 40 個。**
  本機 DB 缺大盤（TWII）、匯率、VIX、SOX、ETF 淨值資料，導致
  `excess_return_vs_benchmark`、`beta_vs_benchmark`、`usd_twd`、`vix`、`sox_mom`
  等 **14 個特徵整欄皆空被自動剔除**。要讓全部 40 個特徵生效需先同步這些資料源（需網路）。
- ⚠ **重要待辦 2：既有籌碼特徵仍有 look-ahead 疑慮。**
  `institutional_net_buy_ratio`、`inst_net_buy_20d`、`inst_accel` 使用「同日」籌碼，
  與新特徵的平移處理不一致。本次刻意不動（避免影響既有模型與回測結果），
  **是否一併平移待需求方確認**；若決定修改，須重跑全部回測並更新天真基準線數字。

## 一、這次（2026-09-30 下午）做完的段落

### 純外資籌碼特徵 ✅
- `apps/stocks/services.py`：
  - 新增常數 `FOREIGN_SHORT_WINDOW`、`FOREIGN_LONG_WINDOW`、`FOREIGN_Z_WINDOW`、
    `FOREIGN_CHIP_LAG_DAYS`、`FOREIGN_FEATURE_COLUMNS`（**唯一欄位清單來源**）
  - 新增獨立純函式 `compute_foreign_chip_features()` + 3 個輔助函式
    （`_consecutive_streak_lengths`、`_consecutive_streak_sums`、`_foreign_trust_divergence`）
  - `build_features()` 的籌碼區塊呼叫上述純函式；無籌碼資料時整組留空
  - 預測端 `allowed_missing` 新增「沒有籌碼資料時放行」判斷（與訓練端對稱）
- `apps/stocks/models.py`：`StockFeatureDaily` 新增 8 個欄位（含中文 verbose_name）
- 遷移：`0015_stockfeaturedaily_foreign_buy_streak_strength_and_more.py`（已套用）
- `apps/stocks/model_training.py`：
  - `FEATURE_COLUMNS`（展開共用清單）、`FEATURE_DESCRIPTIONS`（8 條中文說明）、
    `FEATURE_CATEGORIES`（新增「外資籌碼（純外資）」分類）
  - **修好 `_load_dataset()` 寫死的 `daily_field_names`**（漏改會導致訓練端 KeyError）
- 測試：`apps/stocks/tests/test_foreign_features.py`（16 個單元測試，全過）

### 新增特徵時必須同步的 5 個地方（本次踩到的坑）
1. `apps/stocks/models.py` 的 `StockFeatureDaily` 欄位 + 遷移
2. `apps/stocks/services.py` 的 `FOREIGN_FEATURE_COLUMNS`（或對應常數）
3. `apps/stocks/services.py` `build_features()` 的 `feature_columns` 寫入清單
4. `apps/stocks/model_training.py` `_load_dataset()` 的 `daily_field_names`
5. `apps/stocks/model_training.py` 的 `FEATURE_DESCRIPTIONS` 與 `FEATURE_CATEGORIES`
   （第 3、4 項已改為展開共用常數，之後只要改第 1、2、5 項）

## 二、先前段落（2026-09-30 上午，看板顯示盲測區）


## 一、這次（2026-09-29）做完的段落

### 里程碑 1：模型評估（盲測區＋天真基準線＋precision@門檻）✅
- `apps/stocks/model_training.py` 新增（都已寫好中文註解與參數/回傳說明）：
  - `evaluate_holdout()`：在盲測區算 accuracy/precision/recall/AUC/PR-AUC，
    並與兩種天真基準線對照，另回報 `precision @ 實際門檻`。
  - `_resolve_test_window()`：盲測區間＝`run.test_start/test_end`，沒有就自動取
    `validation_end` 隔天～資料庫最新標籤日。
  - `_naive_persistence_scores()`：時間序 naïve（今天預測＝該股前一日實際標籤）。
  - `_safe_auc()`、`_metrics_at_threshold()`、`_predict_scores_on_subset()`、`_stock_codes_of()`。
- 訓練流程：`repeat_val_scores` 收集每輪驗證集機率 → 算 `val_precision_at_threshold`。
- 關鍵設計：**盲測評估用的是「只用訓練集訓練」的那顆模型**（`split_model`），
  不是 `refit_on_all` 重擬合後的；評估失敗只寫 `run.notes`，不會讓訓練變 failed。

### 里程碑 2：預測輸出與門檻一致化 ✅
- `services.resolve_prediction_threshold(run)`：門檻唯一來源
  （`run.threshold` → 沒有才用 `settings.PREDICTION_THRESHOLD`）。
- `services.predict()`：不再寫死 0.5、寫入 `StockPrediction.threshold_used`、
  回傳多一個 `threshold`；`compute_history_signals()` 與 `views.py` 決策看板都改呼叫同一函式。
- 判定規則全面統一為 `>= 門檻`。

### 資料庫 ✅
- 遷移 `apps/stocks/migrations/0014_modeltrainingrun_test_accuracy_and_more.py` 已產生並套用
  （`ModelTrainingRun` 的 threshold/test_*/naive/at_threshold 共 12 欄 + `StockPrediction.threshold_used`）。

### 開發基本配備 ✅
- `apps/stocks/tests/`（`test_holdout_eval.py`、`test_prediction_threshold.py`）
- `pytest.ini`、`run_tests.sh`（本機一鍵測試）、`AGENTS.md`、`CHANGELOG.md`
- `requirements.txt` 已更新（含本機 Intel Mac 的 torch 2.2.2 限制說明，見 AGENTS.md 二）

## 二、這次的驗證結果（照實回報）

| 檢查 | 指令 | 結果 |
|------|------|------|
| 語法編譯 | `python -m compileall apps/stocks/*.py` | ✅ 通過 |
| 資料庫遷移 | `manage.py makemigrations stocks --skip-checks` / `migrate --skip-checks` | ✅ 0014 產生並套用 |
| 遷移與 models 一致 | `manage.py makemigrations --check --dry-run` | ✅ `No changes detected` |
| 單元＋整合測試 | `pytest apps/stocks/tests -v` | ✅ 27 passed → 補整合測試後 **29 passed** |
| 一鍵回歸 | `./run_tests.sh` | ✅ 全部通過（Django check + 29 passed） |

過程中修掉的真實 bug：`models.py` 第 264 行 `threshold_used` 的引號被跳脫成
`\"...\"`，造成 `SyntaxError` 讓 models 整個載不進來（已修）。
 1. **先跑 `./run_tests.sh`** 確認環境還在（現在應該要看到 **29 passed**）。
## 三、開機後第一件事（建議順序）
   本機目前已安裝 `shap`、`yfinance`（詳見下節）。
 2. **同步真實資料 → 跑一次完整訓練**（最重要的未驗項）：
2. **同步真實資料 → 跑一次完整訓練**（最重要的未驗項）：
   ```bash
   .venv/bin/python manage.py sync_stock_data     # 需要 FinMind / yfinance 網路
   .venv/bin/python manage.py build_features
   .venv/bin/python manage.py build_labels
   # 然後在決策看板/訓練頁面跑一次 LightGBM 訓練，確認：
   #   run.test_start / test_end / test_auc / test_pr_auc / test_naive_*_auc
   #   val_precision_at_threshold / test_precision_at_threshold 都有值
   ```
 3. **決策看板前端**：把盲測區指標與天真基準線對照顯示出來（後端欄位都已備好，
   `views.py` 組 context 的地方已帶這些欄位，前端面板已更新）。
 4. 其餘待辦見 `CHANGELOG.md` 最後一節（test_features 的 look-ahead 測試、
   SQLite 併發寫入驗證、效能／壓力測試、SPEC 驗收標準 5~7）。
   SQLite 併發寫入驗證、效能／壓力測試、SPEC 驗收標準 5~7）。

## 四、環境現況與地雷（別重踩）

- **本機 venv 已裝齊（2026-09-29 16:00 實測）**：Django 6.1.1、pandas 2.3.3、
  numpy 2.3.5、scikit-learn 1.9.1、lightgbm 4.7.0、xgboost 3.4.0、torch 2.2.2、
  **shap 0.52.0（含 numba 0.62.1／llvmlite 0.45.1）、yfinance 1.5.2**、
  pytest 9.1.1 + pytest-django 4.14.0。
  `manage.py check` 現在可以正常通過（只剩一個 `static/` 目錄不存在的 W004 警告，
  與本專案程式無關）。
- ⚠ **TFT 有 numpy 相容性風險**：torch 2.2.2（Intel Mac 的最後一版）與 numpy 2.x
  不相容，匯入時會出現 `Failed to initialize NumPy: _ARRAY_API not found`。
  LightGBM／XGBoost 不受影響；要訓練 TFT 前先把 numpy 降到 1.26.x 試試，
  否則可能出現 torch ↔ numpy 轉換錯誤。
- **Intel Mac 的 torch 上限是 2.2.2**：`requirements.txt` 若寫較新的 torch 會讓
  整份安裝失敗（2026-09-29 實際發生過），詳見 `AGENTS.md`。
- `db.sqlite3` 目前是**本機開發庫**（已套用全部遷移，資料很少）。
- 本專案**不做雲端 CI、不 push 遠端**；測試一律 `./run_tests.sh`。


## 已完成：初步診斷（讀了 README、模型說明.md、backtest_strategy.py、model_training.py 的指標部分）

### 專案本質
- **台股**（非美股）預測系統，Django 5.2 + Celery + Redis
- 分類模型：預測「20 個交易日內漲超過 3%（且進階版不跌破 5% 停損線）」的機率
- 三模型：LightGBM / XGBoost / TFT（Transformer，30 日視窗）
- 32 個特徵（技術面/籌碼面/跨市場/ETF 折溢價/月營收），FinMind + yfinance 爬蟲
- DB：設計為 PostgreSQL/MariaDB（psycopg2 在 requirements），使用者想改 SQLite

### 已做到位的（比一般職訓作品強很多，值得肯定）
1. ✅ 時間序 60/20/20 切分（train/validation/blind test），沒有隨機切
2. ✅ 回測含交易成本：手續費 0.1425%×2 + 證交稅 0.3%（apps/stocks/backtest.py）
3. ✅ 回測有對照買進持有（excess_vs_bnh）、夏普、最大回撤
4. ✅ walk-forward 自動化多輪回測
5. ✅ n_repeats 重複訓練報「AUC 平均±標準差」，存最接近平均的模型
6. ✅ 月營收用公告日（防 look-ahead bias）
7. ✅ diagnostics.py 誤導特徵診斷
8. ✅ 早停、is_unbalance 類別不平衡處理

### 發現的缺口（下次要深入確認 + 寫進優化清單）
1. ❌ **盲測集沒有算 AUC**：model_training.py 的指標全部只算在驗證集（y_val，717~721 行），grep 不到 test_start/test_end/holdout。盲測 20% 只被 backtest_strategy 拿去做策略回測。「最誠實的成績單」其實沒考。
2. ❌ **沒有天真基準線（naive baseline）比較**：全專案 grep 不到 naive/baseline 對照。AUC 0.58 不知道有沒有贏過「預測明天=今天」這種零智慧基準。
3. ❌ **沒有方向命中率指標**：只有 accuracy/precision/recall/AUC。對使用者有意義的「預測會漲的時候真的漲的比率（precision@threshold）+ 覆蓋率」需要補。
4. ⚠️ 未驗證：特徵工程（build_features）是否有隱性 look-ahead（例如用當日收盤後才有的資料預測當日進場）；services.py 1009 行附近註解提到「NaN 連環污染」值得細看。
5. ⚠️ DB 目前是 PostgreSQL/MariaDB 設計，改 SQLite 需檢查：models.py 有無 Postgres 專屬欄位（JSONField 應該 OK）、並發寫入（Celery + SQLite 會有 lock 問題！這是改 SQLite 的最大風險，Celery worker 和 web 同時寫會撞 database is locked）

## 下次開機要做的（按順序）
1. 建 venv：`cd ~/Desktop/stock_predictor && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`（注意 torch cpu 版很大，可能要下載一陣子）
2. 細讀：apps/stocks/services.py（2276 行，build_features/build_labels 主體）、backtest.py、settings.py（204 行）
3. 確認缺口 1/4 是否屬實
4. 產出完整「現況診斷報告 + 優化清單」給使用者確認 → 寫 SPEC.md → 才動工
5. SQLite 改造評估（重點：Celery 並發寫入問題）

## 使用者的驗收標準共識（已談好）
「準」的定義按四層：① 誤差指標需搭配基準線 ② 方向命中率 ③ 回測扣成本後贏過買進持有 ④ 打敗 naive 基準。SPEC 驗收要寫成可測的具體條件。
