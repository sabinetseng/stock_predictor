# AGENTS.md — 台股預測系統（stock_predictor）專案規則

> 本檔是「這個專案專屬」的規則，與全域規則疊加生效；**專案規則優先**。
> 換到別的專案時，不要讓這裡的規定影響那邊。

## 一、這個專案是什麼

- **一句話**：台股 AI 預測系統。用歷史行情／籌碼／跨市場資料訓練分類模型，
  預測「未來 20 個交易日內漲幅超過 3%（進階版要求同時不跌破 5% 停損線）」的機率，
  並提供量化決策看板（K 線 + AI 買賣點 + 動態機率 + 特徵監控）。
- **使用對象**：個人投資者（自己是主要使用者），**不保證獲利、不是自動下單系統**。
- **重要文件（動手前先讀）**：
  - `SPEC.md`：本次優化的需求與驗收標準（**UAT 一律對照最新版**）
  - `DIAGNOSIS.md`：專案現況診斷與缺口清單
  - `PROGRESS_NEXT_SESSION.md`：上次做到哪、下次要做什麼
  - `MODEL_TUNING_GUIDE.md`：模型調校原則（早停、n_repeats、SHAP 診斷）
  - `X_Y_VARIABLE_DEFINITION.md`：32 個特徵的定義
  - `小白名詞手冊.md`、`模型說明.md`：給非工程背景看的說明

## 二、技術棧與環境（本機實測狀態）

| 項目 | 內容 |
|---|---|
| Python | 3.12.10（**專案自己的 venv：`.venv/`**，不裝系統全域） |
| 平台 | macOS 15.7.8 / **Intel x86_64**（重要！見下方限制） |
| Web 框架 | Django 6.1.1（本機 venv） |
| 資料庫 | 本機 `db.sqlite3` + WAL 模式；部署原設計為 PostgreSQL |
| 模型 | LightGBM、XGBoost、TFT（選用，PyTorch 序列模型，Intel Mac 不支援） |
| 資料來源 | FinMind（股價／籌碼／月營收）、yfinance（匯率／大盤／SOX／VIX） |
| 背景任務 | Celery + Redis（`TRAINING_ASYNC=False` 時不使用，預設關閉） |
| 測試 | pytest + pytest-django，一鍵腳本 `./run_tests.sh` |

### ⚠ `requirements.txt` 現為本機 venv 版本（2026-12-03 更新）

`requirements.txt` 已更新為**本機開發環境實際安裝版本**（Django 6.1.1、含 whitenoise）。
**移除項目**：torch（Intel Mac 相容性問題）、celery、gunicorn、redis、kombu、amqp、billiard、psycopg2-binary、win32_setctime（部署專用/Windows專用）。

- 部署時請參考 `render.yaml` 或另行產生 `requirements-prod.txt`。
- 要看「本機實際裝了什麼」請用 `.venv/bin/pip freeze`（不寫檔）。
- 本機 Django **6.1.1**，部署若仍用 5.2.17 需自行對齊或產生部署專用 requirements。

### 本機限制（踩過的坑，別再踩）

1. **Intel Mac 的 torch 只能到 2.2.2**，且 torch 2.2.2 + numpy 2.x 不相容（只影響 TFT）。
   PyTorch 從 2.2.2 之後無 x86_64 macOS wheel。**已從 requirements.txt 移除 torch**。
   TFT 為選用模型（Intel Mac 上不可用），主力模型為 LightGBM / XGBoost。
2. `numba`／`llvmlite` 是 `shap` 的相依套件，會把 numpy 限制在 `<2.4`（本機 2.3.5）。
   可安裝組合：`numpy==2.3.5`、`numba==0.62.1`、`llvmlite==0.45.1`（2026-09-29 實測：這三顆要湊在一起才裝得起來、測試才全過）。
   更新套件後務必重跑 `./run_tests.sh`。
3. **torch 2.2.2 與 numpy 2.x 不相容（只影響 TFT）**：匯入 torch 時會出現
   `UserWarning: Failed to initialize NumPy: _ARRAY_API not found`。
   LightGBM／XGBoost 完全不受影響；但 TFT 在 torch ↔ numpy 轉換時可能失敗。
   若要訓練 TFT，先把 numpy 降到 1.26.x（`lightgbm`/`xgboost` 仍可運作），
   或改用其他解法（例如升級 torch 需換機器，因 Intel Mac 沒有新版 wheel）。
4. 一律用 `.venv/bin/python`、`.venv/bin/pip`，不要 `pip install` 到全域。

## 三、目錄慣例

```
stock_predictor/
├── manage.py
├── run_tests.sh              # 本地一鍵測試（取代雲端 CI）
├── requirements.txt          # 只記錄本專案 venv 內的套件版本
├── SPEC.md / DIAGNOSIS.md / PROGRESS_NEXT_SESSION.md
├── apps/
│   ├── stocks/               # 核心：資料抓取、特徵、訓練、預測、回測
│   │   ├── models.py         # 資料表定義
│   │   ├── services.py       # 商業邏輯（抓資料、特徵、標籤、預測、訊號）
│   │   ├── model_training.py # 訓練與評估（含盲測區、天真基準線）
│   │   ├── tft_model.py      # TFT 序列模型
│   │   ├── diagnostics.py    # SHAP 誤導特徵診斷
│   │   ├── backtest.py       # 回測（含手續費／證交稅）
│   │   ├── views.py          # API 與頁面
│   │   ├── templates/        # 決策看板等模板
│   │   └── tests/            # ✅ 測試放這裡：test_*.py
│   ├── sync/ fx_data/ market_data/   # 各資料來源同步
│   ├── dashboard/ analysis/          # 首頁儀表板、相關性分析
└── trained_models/           # 模型檔（會被 ModelArtifact 備份進資料庫）
```

- **測試檔命名**：`apps/stocks/tests/test_<主題>.py`，一個主題一個檔。
- **不新增** `PERSONAL`／本機絕對路徑到程式碼裡；路徑一律用 `settings.BASE_DIR` 推算。

## 四、這個專案的程式風格（使用者指定，務必遵守）

1. **註解寫好寫滿**：每個函式開頭說明「做什麼、吃什麼參數、回傳什麼」，
   複雜邏輯逐段用中文註解。**這個專案的註解比一般專案更多是刻意的**。
2. **禁止濃縮寫法**：不用 `a += 1`（寫 `a = a + 1`）、不用三元運算子、
   不把多件事塞進一行。
3. **低耦合**：新增功能「加新函式」優先於「改舊函式」；需要的東西一律從參數傳入，
   不依賴全域變數或隱藏共享狀態。
4. **跨模組不要互相 import 到模組層級**（services 與 model_training 之間用
   函式內匯入，避免循環 import）。

## 五、常用指令（最短路徑）

```bash
# 進到專案
cd ~/Desktop/stock_predictor

# 一鍵測試（Django 檢查 + 全部 pytest）
./run_tests.sh

# 只跑某個測試檔
.venv/bin/python -m pytest apps/stocks/tests/test_holdout_eval.py -v

# 資料庫遷移
.venv/bin/python manage.py makemigrations
.venv/bin/python manage.py migrate

# 本機跑網站
.venv/bin/python manage.py runserver

# 資料管線（依序）
.venv/bin/python manage.py sync_stock_data
.venv/bin/python manage.py build_features
.venv/bin/python manage.py build_labels
```

## 六、部署與備份

- **GitHub 只有 main 分支對外（求職展示用），不 push**；優化工作在本機分支進行。
- **不使用雲端 CI**（隱私考量），自動化測試改成本地 `./run_tests.sh`。
- 里程碑完成時提醒使用者「該接外接硬碟備份了」，用 `rsync` 備份整個專案資料夾。
- `.env` 不進版控；金鑰外洩掃描用 `gitleaks`。

## 七、這個專案的驗收定義（使用者已同意）

「準」要分四層驗證，缺一不可：
1. 誤差指標**必須搭配基準線**（不能只報 AUC）
2. **方向命中率**（precision @ 實際使用的門檻）
3. 回測**扣掉交易成本後**要能贏過買進持有
4. **打敗 naive 基準線**（固定預測、時間序 naïve）

詳細可測條件寫在 `SPEC.md` 的驗收標準表。

## 八、新增一個「特徵」時必須同步的地方（2026-09-30 實測踩坑）

新增特徵不是只改一處。目前專案有 5 個地方要對齊，**漏改第 4 項會讓訓練直接 KeyError 崩潰**：

1. `apps/stocks/models.py`：`StockFeatureDaily` 加欄位，並產生遷移
2. `apps/stocks/services.py`：把欄位加進對應的「唯一來源清單」常數
   （例如純外資特徵用 `FOREIGN_FEATURE_COLUMNS`）
3. `apps/stocks/services.py` `build_features()`：確認 `feature_columns` 寫入清單有含它
   （已改為由常數展開，通常不必再手改）
4. `apps/stocks/model_training.py` `_load_dataset()` 的 `daily_field_names`
   （已改為由常數展開，通常不必再手改）
5. `apps/stocks/model_training.py`：`FEATURE_DESCRIPTIONS`（中文說明）與
   `FEATURE_CATEGORIES`（前端分組顯示）各加一筆

**驗證指令**（確認 5 項都對齊，且沒有重複）：
```bash
.venv/bin/python -c "
import os, django
os.environ.setdefault('DJANGO_SETTINGS_MODULE','stock_predictor.settings')
django.setup()
from apps.stocks.model_training import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS, FEATURE_CATEGORIES
covered = [c for _, cols in FEATURE_CATEGORIES for c in cols]
print('特徵總數:', len(FEATURE_COLUMNS), '不重複:', len(set(FEATURE_COLUMNS)))
print('缺中文說明:', [c for c in FEATURE_COLUMNS if c not in FEATURE_DESCRIPTIONS])
print('缺分類:', [c for c in FEATURE_COLUMNS if c not in covered])
"
```

## 九、時間相關特徵的鐵律（本專案最重要的一條）

**任何「事後才公布」的資料，放進 T 日特徵時都必須平移。**

- 目前已知需要平移的：**三大法人買賣超**（當日盤後公布）→ 見 `FOREIGN_CHIP_LAG_DAYS`
- 已正確處理的：月營收（用 `effective_announcement_date` 當保守生效日）
- ⚠ **尚未處理**：`institutional_net_buy_ratio`、`inst_net_buy_20d`、`inst_accel`
  仍是「同日」籌碼，與標籤「T 日收盤價進場」不一致（待需求方決定是否修正）

判斷方法：問自己「**在 T 日收盤的那一刻，這個數字我知道了嗎？**」
若答案是「不知道」，就必須平移；否則回測會漂亮但實盤無效（look-ahead）。

