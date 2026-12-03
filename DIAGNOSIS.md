# 台股預測系統診斷報告

> 診斷時間：2026-09-24 下午
> 診斷基礎：程式碼審查（未跑完整訓練，因套件相容性問題）
> 工作分支：`local-enhance`（GitHub `main` 保持為求職展示版）

## 一、系統概觀

- **框架**：Django 5.2 + Celery + Redis
- **預測目標**：未來 20 個交易日漲幅 > 3%（進階版同時不跌破 5% 停損線）的二分類機率
- **模型**：LightGBM / XGBoost / TFT（序列 Transformer）
- **特徵**：32 個數值特徵（技術面、籌碼面、跨市場、ETF 折溢價、月營收）
- **資料來源**：FinMind（股價、籌碼、月營收）、yfinance（匯率、大盤、費半、VIX）
- **訓練流程**：時間序 60/20/20 切分（訓練/驗證/盲測），走樣訓練（walk-forward）、n_repeats 重複訓練、早停、類別不平衡自動加權
- **回測**：含手續費 0.1425%×2 + 證交稅 0.3%、對照買進持有、計算勝率、平均淨報酬、夏普、最大回撤

## 二、已做到位的優點（比一般職訓作品強很多）

| 項目 | 說明 |
|------|------|
| ✅ 時間序切分 | 訓練/驗證/盲測嚴格按時間切分，避免資料洩漏 |
| ✅ 回測成本 | 手續費與證交稅皆已扣除 |
| ✅ 對照基準 | 回測會同步計算買進持有報酬，並顯示超額績效 |
| ✅ 模型穩定度 | n_repeats 重複訓練報「平均±標準差」，取最接近平均的模型 |
| ✅ 防 look-ahead | 月營收使用公告日對齊；特徵工程有 NaN 檢查；TFT 視窗只用歷史資料 |
| ✅ 誤導特徵診斷 | 整合 SHAP / 置換重要性，自動產出診斷報告 |
| ✅ 早停與子抽樣 | 設定 bagging_fraction/feature_fraction < 1 以確保 n_repeats 標準差有意義 |
| ✅ UI/決策看板 | 一頁式 K 線 + 均線 + AI 買賣點 + 動態突破機率 + 特徵監控 + 策略設定面板

## 三、發現的缺口與風險

### 1. 盲測集未參與模型評估（最重要）
- **位置**：`apps/stocks/model_training.py` 只在驗證集（X_val, y_val）上計算 accuracy / precision / recall / AUC / PR-AUC，盲測集僅被 `backtest_strategy` 用來做策略回測。
- **影響**：我們無法知道模型在真正未見過的資料上的排序能力（AUC），只能從策略盈餘推論，這會混入交易規則、持有期間、停損等變數。
- **建議**：在訓練結束後，額外載入盲測區（`run` 記錄的 validation_end 之後到資料最新日，或額外存一筆 `test_start/test_end`）計算相同指標，並存入 ModelTrainingRun（新增欄位 `test_auc`, `test_pr_auc` 等）。

### 2. 缺少天真基準線（Naive Baseline）對照
- **位置**：全專案搜尋 `naive` / `baseline` 均無結果。
- **影響**：AUC 0.58 是否真的有預測力？或僅是「預測明天=今天」的副產品？沒有基準線無法判斷。
- **建議**：在訓練評估階段加入兩種基準線：
  1. **固定預測**：所有樣本預測為上一階段的實際 label 頻率（或固定 0.5）。
  2. **時間序 naïve**：預測 t+1 的 label 等於 t 的實際 label（對於二分類 label，即昨天是否漲超過 3%），計算其 AUC / PR-AUC 作為下限。

### 3. 缺少方向命中率（Precision @ threshold）作為模型排序能力的輔助指標
- **位置**：現有指標僅有 accuracy/precision/recall（基於 0.5 分類閾值）與 AUC。實際決策看板與策略回測會使用自訂 threshold（如 0.55），但未曾報告該 threshold 下的 precision（也就是「說會漲的時候真的漲的比率」）。
- **影響**：使用者無法直接知道模型在自己實際使用的門檻下的可信度。
- **建議**：在訓練評估與 backtest 中補充計算：
  - `precision_at_threshold`：在驗證集（或盲測集）上，以給定 threshold（可從策略設定或預設 0.5）將機率轉為二分類 label，計算 precision（TP / (TP+FP)）。
  - 可選：`recall_at_threshold`、`f1_at_threshold`。
  - 這些指標不依賴交易規則，純粹反映模型在特定門檻下的分類品質。

### 4. SQLite + Celery 並發寫入風險（若改用 SQLite）
- **位置**：專案預設使用 PostgreSQL/MariaDB（`requirements.txt` 包含 `psycopg2-binary`、`mysqlclient`），但使用者想改 SQLite 以簡化部署。
- **風險**：Celery worker 與 Django Web 進程會同時對同一個 SQLite 檔案進行寫入（例如寫入 `StockFeatureDaily`, `StockLabel`, `ModelTrainingRun`, `StockPrediction`），極易遇到 `database is locked` 錯誤。
- **證據**：SQLite 在預設模式下支援多讀寫寫，但寫入時會独占檔案；高併發時會失敗。
- **緩解方案**（任選其一）：
  a. **採用 WAL 模式**（Write-Ahead Logging）並調整 `busy_timeout`：在 `settings.py` 的 `DATABASES` 中加入 `OPTIONS`: {"timeout": 20, "init_command": "PRAGMA journal_mode=WAL;"}。
  b. **將 Celery 任務導向另一個 SQLite 檔案**（例如只寫入日誌或中間產物），但實作複雜。
  c. **保留 PostgreSQL**（建議）：因為專案已經設計為多用戶、背景任務，PostgreSQL 是最穩妥的選擇，且在本機使用 Docker 或 Homebrew 安裝非常方便。若真的想避免安裝額外服務，可考慮使用 **DuckDB**（單檔分析型）或 **SQLite 但只讓 Web 讀、Celery 只寫入另一個檔案後定期合併**，但超出原始需求。
- **建議**：在評估後，若仍想使用 SQLite，請在 `settings.py` 加入 WAL 與適當 timeout，並且在開發階段大量測試 Celery 任務與 Web 同時寫入的情況。

### 5. 特徵工程的 hidden look‑ahead 風險（需確認）
- **位置**：`apps/stocks/services.py` 中 `build_features`（未展開）與 `services.py` 第 1009 行附近的註解提到「NaN 會連環污染後續約兩個月，這正是預測基準日卡住的元兇之一」。
- **影響**：若特徵計算 inadvertently 使用了未來資料（例如使用當日收盤後才可得的資料來算當日技術指標），則會導致盲測區表現過於樂觀。
- **已做的防護**：月營收使用公告日對齊；特徵工程有滾動窗格但只看過去；不過仍需確認 `build_features` 是否真的只用 t 及以前的資料來計算 t 日的特徵。
- **建議**：對 `build_features` 加入單元測試：給定一段已知資料，驗證每個特徵欄位的值是否只能由當日或以前的原始資料算出。

### 6. 模型預測門檻硬編為 0.5
- **位置**：`apps/stocks/services.py:2175`（TFT 路徑）與 `2259`（樹模型路徑）均使用 `label = int(proba > 0.5)`。
- **影響**：決策看板允許使用者調整 threshold（策略設定面板），但實際寫入 `StockPrediction` 的 label 仍是以 0.5 為門檻，導致看板顯示的機率與 label 可能不一致（例如機率 0.6 但因為 threshold 0.6 而不應該買，可是 label 仍是 1）。這會混淆使用者。
- **建議**：預測時不應該產生 label（或應該使用同一個 threshold 參數）。簡單做法：在 `predict` 中只回傳機率，讓呼叫方依照策略設定自行判斷是否進場。或在 `StockPrediction` 中額外存一欄 `threshold_used`，隨策略設定而變。

## 四、優化建議清單（依預期效益排序）

| 優先順序 | 項目 | 說明 | 預期效益 |
|----------|------|------|----------|
| 1 | 加入盲測集評估（AUC / PR-AUC） | 在 model_training 結束後額外跑一次盲測區指標 | 讓模型評估更誠實，符合「盲測區才是真正的考試」概念 |
| 2 | 加入天真基準線對照 | 計算 naïve fixed 與 naïve time-series 的 AUC/PR-AUC | 能夠判斷模型是否真的學到東西，避免自欺 |
| 3 | 補充 precision/recall @ threshold 指標 | 在驗證/盲測上根據策略 threshold（或一組常見 threshold）計算精準率、召回率 | 直接對應使用者實際操作門檻，易於理解 |
| 4 | 移除或同步預測 label 的 threshold | 讓 `StockPrediction` 只存機率，或把 threshold 當作參數傳入 | 消除看板與實際策略的不一致，減少使用者困惑 |
| 5 | 評估 SQLite 可行性並加上 WAL/timeout | 若真要改 SQLite，在 settings.py 加 journal_mode=WAL、timeout，並測試 Celery 併發寫入 | 讓部署更簡單，同時降低鎖死風險 |
| 6 | 建立單元/整合測試針對特徵工程與 look‑ahead | 使用已知小資料集驗證每個特徵是否只有過去資料可得 | 提高特徵可靠度，防止未來回歸 |
| 7 | 在決策看板顯示模型的盲測 AUC / 基準線對照 | 讓使用者在預設面板就能看到模型的真實水平 | 增加透明度，幫助使用者判斷是否該信任模型

## 五、建議的 SPEC 驗收標準（可寫入 SPEC.md）

以下是建議在 `SPEC.md` 中列出的驗收條件（**必須全部達成**才算完成優化）：

1. **盲測集評估**：`ModelTrainingRun` 新增 `test_auc`, `test_pr_auc`, `test_accuracy` 等欄位；訓練完成後會計算並存入；盲測區 AUC 必須≥ 0.50（隨機猜測為 0.5）且顯著優於天真基準線（見下一條）。
2. **天真基準線對照**：訓練評估必須計算兩種 naïve 基準線的 AUC（固定預測與時間序 naïve）；模型的盲測 AUC 必須優於較好的基準線至少 0.03（即 AUC ≥ 基準線 + 0.03）。
3. **方向命中率**：在驗證區與盲測區上，根據策略頁面預設 threshold（或 0.5）計算 precision（亦稱「陽性預測值」）；盲測區 precision 必須≥ 0.55（即說會漲的時候真的漲的比率超過 55%）。
4. **預測 label 一致性**：`StockPrediction` 模型不再存 `predicted_label`（或若仍存則必須使用與策略設定相同的 threshold 欄位）；決策看板讀取機率時必須與同一個 threshold 做比較。
5. **SQLite 並發安全（若採用）**：在 `settings.py` 中已加入 `OPTIONS`: {"timeout": 20, "init_command": "PRAGMA journal_mode=WAL;"}；並以腳本驗證 10 個並發 Celery 任務與 10 個 Web request 同時寫入不出現 `database is locked` 錯誤。
6. **特徵 look‑ahead 單元測試**：新增 `apps/stocks/tests/test_features.py`，驗證每個特徵欄位在已知時間序上只有過去資料可得；測試必須通過。
7. **回測績效**（現有功能保持）：盲測區策略回測的扣成本總淨報酬必須不低於 0%（即不賠錢）且夏普比率≥ 0.2 作為基本門檻（可依使用者風險容忍度調整）。

> 注意：上述條件均可在不改變現有核心流程的前提下透過新增程式碼、欄位與設定達成；不需要重寫既有模型或資料管線。

## 六、接下來的步驟

1. **建立虛擬環境**（若尚未完成）：
   ```bash
   cd ~/Desktop/stock_predictor
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt   # 若 torch 安裝失敗，可先暫時註解該行，後續再處理
   ```
2. **寫出程式碼變更**（先在 `local-enhance` 分支上）：
   - 修改 `model_training.py` 加入盲測評估與基準線計算。
   - 新增或擴充 `ModelTrainingRun` 欄位（透過 migrations）。
   - 修改 `services.predict` 不再存 label 或加入 threshold 欄位。
   - 如需 SQLite，調整 `settings.py`。
   - 新增單元測試檔案。
3. **撰寫 SPEC.md**（參照上述驗收標準），並取得使用者確認。
4. **實作並執行測試**，確認所有驗收條件達成。
5. **合併回 main**（若使用者決定將優化納入展示版），或保持 `local-enhance` 作為個人精進版。

## 七、結語

你的台股預測系統在資料管線、特徵工程、走樣訓練與成本回測方面已經做得非常扎實，遠超過一般職訓作品。剩下的主要工作是**讓模型評估更加誠實、透明與實用**，以及**在部署上解決可能的併發鎖問題**。按照上述優化清單逐一執行，系統將不只在學術指標上好看，更能在真實使用中提供可信的輔助決策。

> 以下是此次診斷的結論，等待您的確認後我們會正式撰寫 SPEC.md 並開始實作.