# SPEC: 台股預測系統優化規格

## 一、專案方向與目標
- **專案名稱**：台股預測系統（Django 版）
- **核心目標**：在現有資料管線與特徵工程基礎上，提升模型評估的誠實性與透明度，並確保部署穩定性（特別是若改用 SQLite 時的併發安全）。
- **使用對象**：個人投資者或小團隊，作為輔助決策工具（不提供保證收益）。
- **不做的事情**：不保證盈利，不做為自動交易的唯一依據，不涉及真實資金執行。

## 二、功能需求（必備）
1. **資料管線維持現狀**：FinMind + yfinance 爬蟲、特徵工程（32 個特徵）、標籤生成（Return20 > 3% 與 5% 停損線）保持不變。
2. **模型訓練流程保持**：60/20/20 時間序切分、walk-forward、n_repeats 重複訓練、早停、類別不平衡自動加權。
3. **新增模型評估指標**：
   - 在每次訓練結束後，除了驗證區，還需計算盲測區（未參與訓練或驗證的最新資料）的 AUC、PR-AUC、accuracy、precision、recall。
   - 計算兩種天真基準線的 AUC（固定預測與時間序 naïve），並將盲測區 AUC 與基準線做對照。
   - 根據策略頁面預設 threshold（或 0.5）計算精準率（precision @ threshold）在驗證區與盲測區上。
4. **預測輸出調整**：
   - `StockPrediction` 模型僅存機率（predicted_probability），不再存 predicted_label；若需保留 label，則需額外欄位 `threshold_used` 來記錄對應的決策門檻。
   - 決策看板讀取機率時，必須使用同一個 threshold（來自策略設定）進行二分類判斷。
5. **部署穩定性**（若選擇 SQLite）：
   - 在 `settings.py` 的 DATABASES 中加入 OPTIONS: {"timeout": 20, "init_command": "PRAGMA journal_mode=WAL;"}。
   - 測試腳本必須驗證 10 個並發 Celery 任務與 10 個 Web 請求同時寫入不出現 `database is locked` 錯誤。
6. **特徵工程安全**：
   - 新增單元測試 `apps/stocks/tests/test_features.py`，驗證每個特徵欄位在已知時間序上只有過去資料可得。
   - 測試必須在 CI（或本地）中通過。
7. **現有回測功能保持**：盲測區策略回測仍須含手續費 0.1425%×2 + 證交稅 0.3%、對照買進持有、計算勝率、平均淨報酬、夏普、最大回撤。

## 三、驗收標準（必須全部達成）
| 編號 | 條件 | 說明 |
|------|------|------|
| 1 | 盲測集評估 | `ModelTrainingRun` 新增 `test_auc`, `test_pr_auc`, `test_accuracy` 等欄位；訓練完成後會計算並存入；盲測區 AUC ≥ 0.50 且優於天真基準線至少 0.03。 |
| 2 | 天真基準線對照 | 訓練評估必須計算兩種 naïve 基準線的 AUC（固定預測與時間序 naïve）；模型的盲測 AUC 必須優於較好的基準線至少 0.03。 |
| 3 | 方向命中率 | 在驗證區與盲測區上，根據策略頁面預設 threshold（或 0.5）計算 precision（陽性預測值）；盲測區 precision ≥ 0.55。 |
| 4 | 預測 label 一致性 | `StockPrediction` 不再存 `predicted_label`（或若存則需 `threshold_used` 欄位）；決策看板讀取機率時必須與同一個 threshold 做比較。 |
| 5 | SQLite 並發安全（若採用） | `settings.py` 已加入 WAL 與 timeout；並有腳本驗證 10 個並發 Celery 任務與 10 個 Web 請求同時寫入不出現 `database is locked`。 |
| 6 | 特徵 look‑ahead 單元測試 | 新增 `apps/stocks/tests/test_features.py`，驗證每個特徵欄位只有過去資料可得；測試通過。 |
| 7 | 回測績效底線 | 盲測區策略回測的扣成本總淨報酬 ≥ 0% 且夏普比率 ≥ 0.2 作為基本門檻（可依使用者風險容忍度調整）。 |

## 四、非功能需求
- **效能**：訓練單輪（含 n_repeats）在 8 GB RAM、四核心 CPU 上應能在 30 分鐘內完成（視資料量而定）。
- **可觀測性**：訓練過程需輸出詳細 log，包含每個 n_repeats 的指標與早停資訊。
- **可維護性**：所有新增程式碼需符合 PEP 8，並加入適當註解；新增欄位需附帶遷移說明。
- **安全**：不得將 API 金鑰硬編碼；所有金鑰應存於 `.env` 並未納入版本控制。

## 五、版本與里程碑
- **里程碑 0**：SPEC 確認（本文件）。
- **里程碑 1**：完成模型評估新增（盲測、基準線、precision@threshold）。
- **里程碑 2**：完成預測輸出調整與決策看板一致性。
- **里程碑 3**（選擇性）：SQLite WAL 併發安全驗證。
- **里程碑 4**：單元測試通過與文件更新。
- **里程碑 5**：最終驗收並合併至 main（若適用）。

## 六、附錄：名詞解釋
- **AUC**：曲線下面積，衡量模型排序能力。
- **PR-AUC**：精準率-召回率曲線下面積，對不平衡樣本更敏感。
- **天真基準線（Naive Baseline）**：
  
  1. 固定預測：所有樣本預測為同一類別的頻率（或 0.5）。
  
  2. 時間序 naïve：預測 t+1 的 label 等於 t 的實際 label（即昨天是否漲超過 3%）。
- **盲測區**：訓練與驗證後未被模型看過的最新資料段（時間序 60/20/20 中的最後 20%）。
- **WAL**：Write-Ahead Logging，SQLite 的一種寫入模式，可提升併發寫入能力。

## 七、變更記錄

> 規則：SPEC 有變動就要更新本節（日期 + 改了什麼 + 原因），UAT 一律對照最新版。

| 日期 | 改了什麼 | 原因 |
|------|----------|------|
| 2026-09-29 | 新增本節「變更記錄」（原 SPEC 沒有這一節） | 全域規則要求 SPEC 必須有變更記錄，否則日後驗收沒有依據 |
| 2026-09-29 | 驗收標準 4 的實作方式定案：**保留 `predicted_label`，另新增 `threshold_used` 欄位**記錄該筆標籤所用的門檻 | 決策看板與 signals API 已經在讀 `predicted_label`，移除它會連帶改動前端與 3 個 view；加欄位同樣能達成「門檻一致」而不動既有介面 |
| 2026-09-29 | 天真基準線的存放位置定案：新增 `test_naive_fixed_auc`、`test_naive_persistence_auc` 兩個獨立欄位（不塞 JSONField） | 驗收標準 2 要求「對照」，獨立欄位讓查驗、前端顯示與 UAT 都直接可讀 |
| 2026-09-29 | 盲測區判定方式定案：`run.test_start/test_end` 有值就用它，否則＝`validation_end` 隔天到資料庫最新標籤日 | 讓「自動判定」與「使用者自訂」兩種情境都成立，且不必改訓練區間設定介面 |
| 2026-09-29 | 盲測區的 accuracy/precision/recall 固定用門檻 0.5；「實際使用門檻」的表現另存 `val_precision_at_threshold` / `test_precision_at_threshold` | 讓「驗證 vs 盲測」可逐格對照；同時回答「我用的門檻下準不準」這個另一個問題 |
| 2026-09-29 | 門檻來源統一：新增 `services.resolve_prediction_threshold()`，predict／訊號／決策看板都呼叫它；判定一律用 `>=` 門檻 | 驗收標準 4 的精神是「同一顆機率只能有一個答案」，散落各處的 0.5 與 `>`/`>=` 混用會破壞一致性 |
| 2026-09-30 | 決策看板顯示盲測區指標：`stock_detail` 的 `model_runs` 每個架構追加 11 個盲測欄位（`threshold` 改呼叫共用門檻函式），前端加 `renderBlindMetrics()` 三處呼叫 | 驗收標準 1~3 的數字若只躺在資料庫沒人看到等於白做；看板是唯一會被打開的頁面，門檻一致性也要延續到前端顯示 |
| 2026-09-30 | 開發環境追加：本機 venv 安裝 `whitenoise==6.12.0`（與部署版同版本） | `settings.py` 的 MIDDLEWARE 有 `WhiteNoiseMiddleware`，Django 啟動載入中間層就要它；view 層測試 29 過而第 30 個（client 請求看板頁）掛在 import 是證據 |
| 2026-09-29 | 測試層級補強：新增 `apps/stocks/tests/test_holdout_integration.py`（**真實資料庫 + 真實 LightGBM 模型**的整合測試，2 個案例），並把 `./run_tests.sh` 定為回歸入口 | 驗收標準 1~4 是「端到端」行為，只有假物件的單元測試無法證明 `ORM → _load_dataset → 模型 → evaluate_holdout → 寫回欄位` 串得起來 |
| 2026-09-29 | 開發環境與 `requirements.txt` 版本修正：`torch==2.2.2`、`numpy==2.3.5`、`numba==0.62.1`、`llvmlite==0.45.1`、`pytest==9.1.1`、`pytest-django==4.14.0`；並補齊 venv 缺件（yfinance／shap／lightgbm／xgboost／pytest） | 原本寫死的新版 torch、numba、numpy 在本機 Intel Mac 沒有可安裝的 wheel，且 venv 缺 yfinance 會讓 `manage.py check` 直接爆掉——**整個測試環節根本跑不起來**。現行組合是實測「裝得起來 + 29 個測試全過」的版本 |
| 2026-09-30 | 新增 8 個「純外資籌碼特徵」（`foreign_net_buy_ratio_5d`、`foreign_net_buy_ratio_20d`、`foreign_consecutive_buy_days`、`foreign_buy_streak_strength`、`foreign_net_buy_zscore_60d`、`foreign_volume_share`、`foreign_trust_divergence`、`trust_net_buy_ratio_20d`），並以 `FOREIGN_FEATURE_COLUMNS` 當唯一欄位清單來源 | 原本外資與投信被合併成單一「法人買賣超」，兩種不同行為邏輯互相抵銷，看不見外資的真實態度；拆分後模型才能分別學習 |
| 2026-09-30 | **新增的外資特徵一律平移一個交易日**（`FOREIGN_CHIP_LAG_DAYS = 1`）：T 日這列只用 T-1 日（含）以前的外資資料 | 外資買賣超是當日盤後才公布，但標籤以 T 日「收盤價」為進場基準（`build_labels` 的 `return_20`）。直接用 T 日籌碼＝用收盤後才知道的資訊去賺當日收盤起算的報酬，是無法執行的 look-ahead |
| 2026-09-30 | 新增的外資特徵以「股價交易日」為主軸對齊，並對缺漏日使用「最近一次已公布值」補值（`fill_missing_with_last_known=True`） | 若以籌碼日期為主軸，最新交易日（當天籌碼尚未公布）會整列變空，使用者必須退到前一筆才有預測值；補值則避免單日缺漏沿 rolling 窗格污染後續約 20 列 |
| 2026-09-30 | ⚠ **已知待決事項（尚未修改）**：既有的 `institutional_net_buy_ratio`、`inst_net_buy_20d`、`inst_accel` 仍是「同日」籌碼，具有與上述相同的 look-ahead 疑慮。本次**刻意不動**既有欄位，以免影響既有模型與回測結果 | 依專案規範「加新函式優先於改舊函式、不牽一髮動全身」。是否一併平移屬需求變更，需使用者確認後另案處理（屆時須重跑全部回測並更新基準線數字） |

| 2026-12-03 | 專案大幅清理：requirements.txt 更新為本機 venv 版本（Django 6.1.1、移除 torch/部署套件）；UI 術語去 AI 化（AI→模型/量化）；移除部署專用套件與 torch（Intel Mac 相容性問題） | 配合專案現況更新規格，簡化依賴、統一術語 |

---

*此 SPEC 參考了診斷報告（DIAGNOSIS.md）中的發現與建議，如有異議請在 issue 中討論。*