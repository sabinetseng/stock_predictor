# CHANGELOG

## 2026-12-03 — 專案大幅清理：依賴更新、去 AI 化、移除 torch

### 變更摘要
專案現代化清理：requirements.txt 更新為本機 venv 版本、UI 術語去 AI 化、移除 Intel Mac 不相容的 torch、清理部署專用套件。

### 主要變更

#### 1. requirements.txt 完全重寫（本機 venv 版本）
- **Django 6.1.1**（原 5.2.17 部署版）
- **移除 torch**（Intel Mac 上 torch 2.2.2 + numpy 2.x 不相容，TFT 為選用模型）
- **移除部署專用套件**：celery、gunicorn、redis、kombu、amqp、billiard、psycopg2-binary
- **移除 Windows 專用**：win32_setctime
- 保留 whitenoise 6.12.0（Django 開發環境需求）
- 所有套件版本更新至本機 venv 實際安裝版本

#### 2. UI 術語去 AI 化
- `AI 預測` → `模型預測` / `執行預測`
- `AI 買賣點` → `模型買賣訊號`
- `AI 推論結果` → `模型判讀結果`
- `AI 模型架構` → `模型架構`
- `AI 買進機率門檻` → `買進機率門檻`
- `突破機率` → `上漲機率`
- 影響檔案：dashboard/index.html、stocks/detail.html、stocks/strategy_settings.html

#### 3. TFT 模型定位調整
- TFT 定位為**選用模型**（Intel Mac 不支援）
- 主力模型：LightGBM、XGBoost
- torch 已從 requirements.txt 移除，需 TFT 時自行安裝（Apple Silicon / Linux）

#### 4. 文件更新
- SPEC.md：移除無關的 Telegram/Threads 知識庫內容，新增 2026-12-03 變更記錄
- AGENTS.md：更新技術棧、requirements.txt 說明、本機限制
- requirements.txt：重寫為本機 venv 實際版本，移除 torch/部署套件

### 測試
- 所有 50 個測試通過（Django check + pytest）
- gitleaks 檢測：無機密洩漏

---

## 2026-09-30 — 純外資籌碼特徵（外資／投信分開，含公告時差處理）

> 承接同日「看板顯示盲測區」段落。
> 本次回答需求方的問題：「加入外資相關資訊，有機會提高預測嗎？」
> 結論：**有機會，但要拆開、而且要處理公告時差**。以下為實作內容。

### 新增功能

**8 個「純外資」籌碼特徵（`apps/stocks/services.py` + `apps/stocks/models.py`）**

原本外資與投信被合併成單一 `institutional_net_buy`，但兩者行為邏輯不同
（外資偏基本面長線、投信偏季底作帳短線），合併會互相抵銷。本次拆開，新增：

| 特徵 | 意義 |
|---|---|
| `foreign_net_buy_ratio_5d` | 外資近 5 日累計買超 ÷ 近 5 日成交量 |
| `foreign_net_buy_ratio_20d` | 外資近 20 日版本（中期態度） |
| `foreign_consecutive_buy_days` | 外資連續買超天數（負值為連續賣超） |
| `foreign_buy_streak_strength` | 目前這段連續買超的累計張數 |
| `foreign_net_buy_zscore_60d` | 相對自身近 60 日的標準分數（消除個股規模差異） |
| `foreign_volume_share` | 外資當日買超佔當日成交量比例 |
| `foreign_trust_divergence` | 外資與投信方向背離程度（正＝外資買投信賣） |
| `trust_net_buy_ratio_20d` | 投信 20 日買超佔比（外資的對照組） |

**關鍵正確性處理：公告時差（避免 look-ahead）**
- 外資買賣超是**當日盤後**才公布，但標籤以 T 日**收盤價**為進場基準
  （`build_labels` 的 `return_20 = (p_future - p_t) / p_t`）。
- 因此新特徵全部**平移一個交易日**（`FOREIGN_CHIP_LAG_DAYS = 1`）：
  T 日這列只用 T-1 日（含）以前的籌碼資料。
- 實作位置刻意放在**獨立的純函式** `compute_foreign_chip_features()`，
  需要的資料全部由參數傳入，不依賴 ORM 或全域狀態 → 可單元測試。

**主軸改為「股價交易日」＋缺漏值沿用最近一次已公布值**
- 以 `price_df` 的交易日為主軸把籌碼對齊進來，最新交易日（當天籌碼還沒公布）
  仍算得出特徵，不必退回前一筆才能預測。
- `fill_missing_with_last_known=True`：單日缺漏沿用上一個已知值，
  避免缺值沿 rolling 窗格污染後續約 20 列。

### 修正的問題（過程中發現）

- **`_load_dataset()` 有一份寫死的欄位清單**（`daily_field_names`），
  新增特徵時漏改會讓訓練端直接 `KeyError` 崩潰。
  已改為展開共用的 `FOREIGN_FEATURE_COLUMNS`。整合測試
  `test_evaluate_holdout_with_real_database_and_model` 正是抓到這個錯誤的測試。

### 測試

- 新增 `apps/stocks/tests/test_foreign_features.py`，**16 個單元測試**：
  - 公告時差：改 T 日籌碼 → 所有特徵列不變（look-ahead 防護）
  - 對照組：改 T-1 日籌碼 → 只有 T 日那列改變（確保不是「整欄都不動」的假通過）
  - 已知數值驗證（25%、10%）、連續天數／累計張數、背離正負號、z-score 歷史不足給缺值
  - 缺漏值沿用上一個已知值、最新交易日仍有值、可關閉補值
  - 8 個新特徵在「訓練清單／中文說明／分類」三者齊備，且特徵清單無重複
- `./run_tests.sh` → ✅ **50 passed**（34 → 50）

### 真實資料驗證（本機 `db.sqlite3`，股票 2330）

- `build_features 2330` → 2,123 筆；8 個新特徵各有 2,063 ~ 2,123 筆有值。
- 最新交易日 `2026-09-30` 已有值：外資近 5 日淨賣超 3.19%、連續賣超 2 天、
  外資賣／投信買（背離 −0.168）。
- `train_model ... --stocks 2330 --model-version v-foreign` 成功：
  AUC=0.5987、盲測 AUC=0.6878（加特徵前為 0.5966／0.6944，
  **差異在 1 檔股票 242 筆訓練資料下屬雜訊範圍，不能解讀為無效或有效**）。
- 確認 8 個新特徵**全部進入模型**（`used_cols` 含全部 8 個，資料 358 列全有值）。

### ⚠ 本次發現的兩個重要事實（尚未處理）

1. **模型目前只用 26 個特徵，不是 40 個**：本機 DB 缺少大盤（TWII）、
   匯率、VIX、SOX、ETF 淨值資料，導致 `excess_return_vs_benchmark`、
   `beta_vs_benchmark`、`usd_twd`、`vix`、`sox_mom` 等 **14 個特徵整欄皆空被自動剔除**。
   要讓全部 40 個特徵生效，需先同步這些資料源（需網路）。
2. **既有籌碼特徵仍有 look-ahead 疑慮**：`institutional_net_buy_ratio`、
   `inst_net_buy_20d`、`inst_accel` 使用「同日」籌碼。本次刻意不動既有欄位
   （避免影響既有模型與回測），是否一併平移**待需求方確認**，屆時須重跑回測。

---

## 2026-09-30 — 看板顯示盲測區＋白盒化測試補強

> 承接 2026-09-29 的里程碑 1＋2（盲測評估、門檻一致化）。
> 本次把「只有資料庫看得到的數字」搬上決策看板，並把測試補到「頁面真的會動」的層級。

### 新增功能

**決策看板前端顯示盲測區指標（`apps/stocks/templates/stocks/detail.html`）**
- 左欄新增「模型評估（盲測區）」面板：盲測 AUC／PR-AUC／準確率／精確率／召回率、
  天真基準線（固定預測 0.50、時間序 naïve）、盲測區 precision @ 門檻、
  驗證區 precision @ 門檻共 9 格。
- 新增 `renderBlindMetrics()`：依右欄架構下拉選單從 `MODEL_RUNS` 取數填表；
  無該架構紀錄時顯示 `-`（並非報錯）。
- 三處呼叫點：門檻調整（`refreshThresholdDependent`）、架構切換、AI 預測完成後，
  與 `renderMetrics()` 同步觸發。

**`apps/stocks/views.py`（`stock_detail`）**
- `model_runs` 每個架構追加 11 個盲測欄位（`test_*`、`test_naive_*`、
  `val/test_precision_at_threshold`），None 保持 null 交給前端顯示 `-`。
- `threshold` 與 fallback 改呼叫 `services.resolve_prediction_threshold()`，
  把最後兩處寫死 0.5 的地方清掉——全專案再也找不到散落的 `> 0.5` 門檻。

### 新增測試

- `test_stock_detail_context_carries_holdout_metrics()`（`test_prediction_threshold.py`）：
  建含完整盲測欄位的已完成訓練紀錄＋股票，用 test client 真的 GET `/stocks/2330/`，
  驗 `model_runs_json` 帶正確欄位值、HTML 含「盲測區」字樣。
  施作時順手抓到真 bug：本機 venv 缺 `whitenoise` → client 測試在中間層載入就掛；
  已裝 `whitenoise==6.12.0`（與部署版同版本，見 AGENTS.md）。
- `./run_tests.sh`：**30 passed**（29 → 30；舊測試全數通過，無回歸）。

### 修正

- `apps/stocks/templates/stocks/detail.html`：清掉壞 patch 留下的跳脫引號（`\"`）與
  `renderFeatTable` 尾端多出的一個 `}`；並還原「資料日期列」的原始轉義寫法
  （該行在 HEAD 版就是 `\"`，屬該行既有風格，不動它）。

## 2026-09-29（第二段落）— 環境修復 + 盲測評估整合測試

> 上一段落（里程碑 1＋2）的實作內容見下一節。本段落處理「測試跑不起來」這個
> 更根本的問題，並把盲測評估用**真實資料庫 + 真實模型**驗證一次。

### 修正（開發環境 — 這才是原本的阻擋點）

`manage.py check` 原本直接 `ModuleNotFoundError: No module named 'yfinance'`
（URLconf → services → `import yfinance`），代表整套測試無法執行。原因有兩層：

1. `requirements.txt` 把 torch 釘在 `2.13.0+cpu`，**Intel Mac（x86_64）沒有這顆
   wheel**，造成整份 `pip install -r` 中途失敗 → 後面的 lightgbm/xgboost/shap/
   yfinance 一個都沒裝進去。
2. `numba`/`llvmlite`/`numpy` 的版本彼此衝突（`shap` 需要 numba，而 numba 0.62.1
   要求 `numpy<2.4`，原本釘的 `numpy==2.5.1` 無解）。

處置：把 venv 補齊，並讓 `requirements.txt` 記錄「實測可安裝」的組合。

| 套件 | 修正前 | 修正後（本機實測可裝） |
|------|--------|------------------------|
| `torch` | 2.13.0+cpu | **2.2.2**（Intel Mac 最後一版，上一段落已改，本次確認） |
| `numpy` | 2.5.1 | **2.3.5** |
| `numba` | 0.67.0 | **0.62.1** |
| `llvmlite` | 0.49.0 | **0.45.1** |
| `pytest` | 9.0.1 | **9.1.1** |
| `pytest-django` | 4.11.1 | **4.14.0** |

（每個修正都在 `requirements.txt` 留了中文註解說明「為什麼不能升級」。）

#### ⚠ 同時查出的事實：`requirements.txt` 不是本機 venv 的快照

比對 `pip freeze` 後發現：檔內有 **34 個版本與本機不同**（最顯著的是
`django==5.2.17`，本機 venv 其實是 **6.1.1**）、**21 個套件本機根本沒裝**
（celery／kombu／gunicorn／whitenoise／psycopg2-binary／redis…＝部署才需要）。
代表這份檔是**部署用凍結清單**，上面的 torch/numpy/numba 修正等於同時把部署
環境釘成「Intel Mac 可安裝的舊版組合」（Linux 也裝得起來，只是較舊）。

- 因此**不可**用 `pip freeze > requirements.txt` 重寫（會洗掉部署需要的 celery 等）。
- 代價與解法（platform marker / 另開 `requirements-dev.txt`）已寫進 `AGENTS.md` 二。
- ⚠ 這也意味著「本機測試全過」不等於「部署環境（Django 5.2.17）也全過」。

### 新增測試：`apps/stocks/tests/test_holdout_integration.py`

上一段落的 27 個測試全部用假物件／純函式，無法證明「串得起來」。這一檔補的是
整合測試（真的建資料庫資料、真的訓練模型）：

- `test_evaluate_holdout_with_real_database_and_model()`
  建 1 支股票 × 40 個日期的 `StockFeatureDaily` + `StockLabel` → 呼叫真實
  `_load_dataset()` 組資料集 → 真的訓練 `LGBMClassifier` → 跑 `evaluate_holdout()`，
  驗證：盲測區間推算正確（`2025-01-31`～`2025-02-09`）、`n_test == 10`、
  模型指標算得出來、固定基準線恆 0.5、時間序 naïve 少第一天（`n_common == 9`）、
  `precision @ 門檻` 落在合法範圍。
- `test_holdout_fields_can_be_saved_and_read_back()`
  驗證驗收標準 1 新增的 10 個欄位真的能寫進資料庫並讀回來（不是只在 Python 記憶體裡）。

> 刻意用 LightGBM 而非 TFT：TFT 在本機有 torch↔numpy 相容性風險（見 `AGENTS.md` 二）。

### 本次驗證結果（逐項）

## 2026-09-30（第三段落）— 決策看板前端顯示盲測區指標與天真基準線
> 上一段落（環境修復 + 盲測評估整合測試）的實作內容見上節。本段落實作決策看板前端顯示盲測區指標與天真基準線對照，使使用者能直接在介面上看到模型在未見過資料上的表現。

### 新增功能

- `apps/stocks/templates/stocks/detail.html`：新增「盲測區評估」面板，顯示盲測區 AUC、PR-AUC、準確率、精確率、召回率、天真基準線（固定預測AUC=0.5、時間序 naïve AUC）、盲測區 precision @ 門檻、驗證區 precision @ 門檻。
- `apps/stocks/templates/stocks/detail.html`：新增 JavaScript 函式 `renderBlindMetrics()`，根據目前選擇的模型架構從 `MODEL_RUNS` 讀取對應數值並更新面板。
- `apps/stocks/templates/stocks/detail.html`：在 `refreshThresholdDependent()`、模型架構切換事件處理器、`預測` 按鈕點擊處理器中，於呼叫 `renderMetrics()` 後加入 `renderBlindMetrics()` 呼叫，確保門檻或模型切換時立即更新顯示。
- `apps/stocks/views.py`：在 `model_runs` 建構時，為每個模型架構新增 `test_start`、`test_end`、`test_accuracy`、`test_precision`、`test_recall`、`test_auc`、`test_pr_auc`、`test_naive_fixed_auc`、`test_naive_persistence_auc`、`val_precision_at_threshold`、`test_precision_at_threshold` 欄位，供前端使用。

### 本次驗證結果（逐項）

| 驗收項目 | 指令 | 結果 |
| 驗收項目 | 指令 | 結果 |
|---|---|---|
| Django 系統檢查 | `.venv/bin/python manage.py check` | ✅ 通過（僅剩 `static/` 目錄不存在的 W004 警告，與程式無關） |
| 遷移與 models 一致性 | `manage.py makemigrations --check --dry-run` | ✅ `No changes detected`（0014 已覆蓋全部新欄位且已套用） |
| 新增整合測試 | `pytest apps/stocks/tests/test_holdout_integration.py -v` | ✅ 2 passed |
| 全部測試（回歸） | `./run_tests.sh` | ✅ **29 passed**（27 → 29，舊測試無一被改壞） |

### 尚未完成（下次接續）

1. 真實資料底圖：本機資料庫是空的 → 先同步資料，再用真實資料跑一次完整訓練，確認 `test_*` 欄位真的有值（驗收標準 7 的績效底線也依賴此步驟）。
2. SQLite 併發寫入驗證（SPEC 驗收標準 5）。
3. `apps/stocks/tests/test_features.py`（特徵 look-ahead 驗證，SPEC 驗收標準 6）。
4. 效能／壓力測試（真實最大資料量，SPEC 驗收標準 7）。
5. ⚠ TFT 的 torch 2.2.2 ↔ numpy 2.x 相容性（只影響 TFT）。

| 真實訓練執行（新欄位是否寫入） | 尚待資料同步 | ⏳ **未驗證**：本機 `db.sqlite3` 各表皆 0 筆，需先跑 `sync_stock_data → build_features → build_labels` |

### 尚未完成（下次接續；本清單取代上一段落的同名單元）

1. ~~整合測試：實際呼叫 `services.predict()` 驗證門檻與 `threshold_used`~~
   ✅ 已存在（`test_prediction_threshold.py` 的 StubModel 整合測試，同一日第一段落已寫）。
2. **真實資料底圖**：本機資料庫是空的 → 先同步資料，再用真實資料跑一次完整訓練，
   確認 `test_*` 欄位真的有值（驗收標準 7 的績效底線也依賴這一步）。
3. 決策看板前端顯示盲測區指標與天真基準線對照（後端欄位已備好，`views.py` context 未帶）。
4. `apps/stocks/tests/test_features.py`（特徵 look-ahead 驗證，SPEC 驗收標準 6）。
5. SQLite 併發寫入驗證（SPEC 驗收標準 5）。
6. 效能／壓力測試（真實最大資料量，SPEC 驗收標準 7）。
7. ⚠ TFT 的 torch 2.2.2 ↔ numpy 2.x 相容性（只影響 TFT）。

## 2026-09-29 — 里程碑 1＋2：盲測區評估／天真基準線／門檻一致化

> 依 `SPEC.md` 功能需求 3、4 與驗收標準 1~4 實作。
> 本日為「下午 16:25 關閉網路前的收尾段落」，尚未完成的部分列在最後。

### 新增功能

**`apps/stocks/model_training.py`（里程碑 1：模型評估）**
- `evaluate_holdout()`：訓練完成後在**盲測區**（驗證區之後的最新資料）計算
  accuracy / precision / recall / AUC / PR-AUC，並與兩種天真基準線對照，
  同時回報 `precision @ 實際門檻`。
- 新增輔助函式（個別可單獨測試）：
  - `_resolve_test_window()`：決定盲測區間（未指定時＝validation_end 之後到最新標籤日）
  - `_stock_codes_of()`：解析 `run.stock_codes`（空字串＝全部股票）
  - `_naive_persistence_scores()`：時間序 naïve 基準線（今天預測＝該股前一日實際標籤）
  - `_safe_auc()`：單一類別／空資料回 `None`，不讓評估爆掉
  - `_metrics_at_threshold()`：以指定門檻算 accuracy / precision / recall
  - `_predict_scores_on_subset()`：樹模型送子集合；TFT 送整段（暖視窗）再對回索引
- 訓練流程新增 `repeat_val_scores`（每輪驗證集機率），供 `precision @ 門檻` 使用，
  不必為了這個數字重新推論一次。
- 盲測評估**失敗不影響訓練結果**，只把原因寫進 `run.notes`。

**`apps/stocks/services.py`（里程碑 2：預測輸出調整）**
- 新增 `resolve_prediction_threshold(run)`：**門檻的唯一來源**
  （優先 `run.threshold`，否則 `settings.PREDICTION_THRESHOLD`）。
- `predict()`：改用上述門檻（不再寫死 0.5）、寫入 `StockPrediction.threshold_used`、
  回傳值新增 `threshold`，訊息也一併顯示門檻。
- `compute_history_signals()`：改呼叫同一個門檻函式，決策看板與預測不再各算各的。
- 判定規則統一為 `>= 門檻`（predict／訊號／訓練端評估三處一致）。

**`apps/stocks/views.py`**
- 決策看板的預設門檻改呼叫 `services.resolve_prediction_threshold()`。

### 資料庫變更（遷移 `apps/stocks/migrations/0014_modeltrainingrun_test_accuracy_and_more.py`）

`ModelTrainingRun` 新增欄位：
| 欄位 | 用途 |
|------|------|
| `threshold` | 這個模型的決策門檻（預設 0.5） |
| `test_start` / `test_end` | 盲測區間（自動判定或使用者指定） |
| `test_accuracy` / `test_precision` / `test_recall` | 盲測區分類指標（門檻固定 0.5，與驗證區同慣例） |
| `test_auc` / `test_pr_auc` | 盲測區排序能力（DIAGNOSIS.md 缺口 1） |
| `test_naive_fixed_auc` | 天真基準線：固定預測（依定義恆為 0.5） |
| `test_naive_persistence_auc` | 天真基準線：時間序 naïve（DIAGNOSIS.md 缺口 2） |
| `val_precision_at_threshold` | 驗證區 precision @ 實際門檻（DIAGNOSIS.md 缺口 3） |
| `test_precision_at_threshold` | 盲測區 precision @ 實際門檻 |

`StockPrediction` 新增欄位：`threshold_used`（這筆標籤是用哪個門檻算出來的）。

### 設定變更（`stock_predictor/settings.py`）
- `DATABASES`：PostgreSQL → 本機 SQLite（`BASE_DIR/db.sqlite3`）並開啟 WAL +
  `timeout=20`（對應 SPEC 功能需求 5）。
- 新增 `PREDICTION_THRESHOLD = 0.5`（全域預設門檻；門檻的可調來源在訓練紀錄上）。

### 開發基本配備（新增檔案）
- `apps/stocks/tests/`：`test_holdout_eval.py`（純函式單元測試）、
  `test_prediction_threshold.py`（門檻優先序）
- `pytest.ini`、`run_tests.sh`（本機一鍵測試，取代雲端 CI）、`AGENTS.md`（專案專屬規則）

### 修正
- `apps/stocks/models.py`：`threshold_used` 的引號被跳脫成 `\"...\"`，造成
  `SyntaxError` 讓整個 models 無法載入（已修）。

### 本次驗證結果
- `python -m compileall`：✅ 通過
- `manage.py makemigrations / migrate --skip-checks`：✅ 0014 產生並套用成功
- `pytest apps/stocks/tests -v`：✅ 27 passed
- `./run_tests.sh`（一鍵腳本）：✅ 全部通過（Django check 通過 + 27 passed；
  只剩 `static/` 目錄不存在的 W004 警告，與本專案程式無關）
- 順手修好 `run_tests.sh`：原本 `set -e` 會在 Django check 失敗時直接中止、
  跑不到 pytest（環境少套件時很容易誤判成「測試掛掉」），改為警告後繼續並在最後總結。

### 尚未完成（下次接續）
1. 整合測試：實際呼叫 `services.predict()` 驗證「標籤依 run.threshold 判定 + 寫入
   `threshold_used`」（`test_prediction_threshold.py` 已預留 import 與說明）。
2. 決策看板前端顯示盲測區指標與天真基準線對照（後端欄位已備好）。
3. `apps/stocks/tests/test_features.py`（特徵 look-ahead 驗證，SPEC 驗收標準 6）。
4. SQLite 併發寫入驗證（10 個並發寫入不出現 `database is locked`，SPEC 驗收標準 5）。
5. 以「真實最大資料量」跑效能／壓力測試與盲測績效底線（SPEC 驗收標準 7）。
6. 用真實資料跑一次完整訓練，確認新欄位真的有寫入（本次只驗到程式邏輯，
   尚未跑真實訓練）。
7. ⚠ TFT 在 Intel Mac 上有 torch 2.2.2 與 numpy 2.x 的相容性警告，
   要訓練 TFT 前先處理（見 `AGENTS.md` 二）；LightGBM／XGBoost 不受影響。
