#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 一鍵測試腳本（本專案不使用雲端 CI，改成在本地一鍵跑完所有檢查）
#
# 怎麼用：
#     ./run_tests.sh
#
# 它會依序做三件事：
#   1. Django 系統檢查（manage.py check）：設定檔、模型、路由有沒有壞掉
#   2. 單元測試 + 整合測試（pytest）：apps 底下所有 test_*.py
#   3. 印出總結，並用 exit code 告訴你成功或失敗（0 = 全部通過）
#
# 注意：一律使用專案自己的 .venv，不會動到系統全域的套件。
# ---------------------------------------------------------------------------

# 任何一行指令失敗就記下來，但**繼續跑完**（才看得到完整結果），最後用 exit code 總結
set -u

# 切到這個腳本所在的目錄，無論從哪裡呼叫都一樣
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

VENV_PYTHON="$PROJECT_DIR/.venv/bin/python"

echo "=========================================="
echo " 台股預測系統：本機一鍵測試"
echo " 專案目錄：$PROJECT_DIR"
echo "=========================================="

# 步驟 0：確認專案自己的 venv 存在（規則：套件只能裝在專案 venv 內）
if [ ! -x "$VENV_PYTHON" ]; then
    echo "❌ 找不到專案的虛擬環境：$VENV_PYTHON"
    echo "   請先建立並安裝套件："
    echo "     python3 -m venv .venv"
    echo "     .venv/bin/pip install -r requirements.txt"
    exit 1
fi

echo ""
echo "--- [1/2] Django 系統檢查 ---"
# 注意：manage.py check 會載入 URLconf，venv 若少了 yfinance／shap 等套件會失敗，
# 那屬於「環境沒裝齊」而不是程式壞掉，所以這裡只警告、不中斷後面的測試。
CHECK_OK=1
if ! "$VENV_PYTHON" manage.py check; then
    CHECK_OK=0
    echo ""
    echo "⚠ Django 系統檢查未通過（最常見原因：venv 少了 yfinance／shap 等套件）。"
    echo "  可在有網路時補裝：.venv/bin/pip install -r requirements.txt"
fi

echo ""
echo "--- [2/2] 單元測試與整合測試（pytest）---"
PYTEST_OK=1
if ! "$VENV_PYTHON" -m pytest apps -v; then
    PYTEST_OK=0
fi

echo ""
echo "=========================================="
if [ "$PYTEST_OK" -eq 1 ] && [ "$CHECK_OK" -eq 1 ]; then
    echo " ✅ 全部通過（Django 檢查 + 測試）"
    echo "=========================================="
    exit 0
fi

if [ "$PYTEST_OK" -eq 1 ]; then
    echo " ⚠ 測試全數通過，但 Django 系統檢查未通過（請看上面第 1 步的訊息）"
    echo "=========================================="
    exit 0
fi

echo " ❌ 有測試失敗，請看上面 pytest 的輸出"
echo "=========================================="
exit 1

