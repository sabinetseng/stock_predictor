# 專案診斷進度（給下次開機的 Cline 看）

> 建立時間：2026-09-24 約 16:23。使用者要求 4:25 前收尾，下次開機繼續。
> 工作分支：`local-enhance`（GitHub main 為求職展示版，凍結不動、不 push）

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
