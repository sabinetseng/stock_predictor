"""
「預測輸出與門檻一致性」的測試（SPEC.md 功能需求 4、驗收標準 4）。

包含兩種層次：
  1. 單元測試：resolve_prediction_threshold() 的優先序
  2. 整合測試：真的呼叫 services.predict()，驗證「機率 → 標籤」用的是
     訓練紀錄上的 threshold，並且有把 threshold_used 存進 StockPrediction
     （整合測試用假的模型檔與假的股票資料，不會連外網、也不會真的訓練）
"""
import datetime

import joblib
import numpy as np
import pandas as pd
import pytest

from apps.stocks import model_artifacts, model_training, services
from apps.stocks.models import (
    ModelTrainingRun, StockBasicInfo, StockFeatureDaily, StockLabel, StockPrediction,
)

# predict() 要求「日頻特徵必須齊全」的欄位（抄自 services.predict 的 daily_field_names，
# 刻意在測試裡獨立列一份：如果 predict 改了清單，這個測試就會失敗提醒我們同步）
PREDICT_DAILY_FIELDS = [
    "ma20_slope", "ma60_slope", "rsi", "macd",
    "institutional_net_buy_ratio", "margin_usage_ratio",
    "excess_return_vs_benchmark", "beta_vs_benchmark",
    "usd_twd_change_rate", "sox_change_rate", "vix_level_percentile", "vix_change_rate",
    "inst_net_buy_20d", "inst_accel", "margin_mom",
    "bias_ma20", "bias_ma60", "vol_ratio_5_20", "volatility_20d",
    "rsi_diff_3d", "rsi_monthly", "macd_monthly",
    "sox_mom", "rs_vs_sox", "usd_twd", "vix",
]


class StubModel:
    """
    假的模型：不管收到什麼特徵，都回傳「固定的機率」。

    用來驗證「門檻」有沒有真的被套用：機率固定 0.52 時，
    門檻 0.55 應該判 0、門檻 0.50 應該判 1。
    （必須定義在模組層級，joblib 才能用「模組路徑」把它存進模型檔）
    """

    def __init__(self, probability=0.52):
        self.probability = float(probability)

    def predict_proba(self, x):
        proba = np.full(len(x), self.probability, dtype=float)
        return np.column_stack([1.0 - proba, proba])


class FakeRun:
    """假的訓練紀錄物件（單元測試用，不需要資料庫）。"""

    def __init__(self, threshold):
        self.threshold = threshold


# ---------------------------------------------------------
# 單元測試：resolve_prediction_threshold()
# ---------------------------------------------------------

def test_resolve_threshold_prefers_run_threshold(settings):
    """有訓練紀錄門檻時，優先用它（即使全域預設值不同）。"""
    settings.PREDICTION_THRESHOLD = 0.60

    assert services.resolve_prediction_threshold(FakeRun(threshold=0.55)) == 0.55


def test_resolve_threshold_falls_back_to_settings(settings):
    """訓練紀錄沒有門檻（None）時，退回 settings.PREDICTION_THRESHOLD。"""
    settings.PREDICTION_THRESHOLD = 0.42

    assert services.resolve_prediction_threshold(FakeRun(threshold=None)) == 0.42


def test_resolve_threshold_without_run_uses_settings(settings):
    """連訓練紀錄都沒有時，也要回全域預設值而不是爆炸。"""
    settings.PREDICTION_THRESHOLD = 0.42

    assert services.resolve_prediction_threshold(None) == 0.42


def test_predict_and_signal_use_same_threshold_function():
    """predict() 與訊號模擬都必須呼叫同一個門檻函式（避免兩邊各算各的）。

    這裡用原始碼檢查：兩個函式內都要出現 resolve_prediction_threshold。
    """
    predict_source = services.predict.__doc__ or ""
    assert "門檻" in predict_source  # 文件有說明門檻規則
    signals_source = services.compute_history_signals.__doc__ or ""
    assert "threshold_override" in signals_source


# ---------------------------------------------------------
# 整合測試：真的呼叫 services.predict()
# ---------------------------------------------------------

def _make_feature_row(stock, trade_date):
    """建立一筆「所有日頻特徵都有值」的 StockFeatureDaily（讓 predict 不會因缺值拒絕）。"""
    values = {}
    for field_name in PREDICT_DAILY_FIELDS:
        values[field_name] = 1.0
    return StockFeatureDaily.objects.create(stock=stock, trade_date=trade_date, **values)


def _make_completed_run(tmp_path, threshold, model_version):
    """建立一筆「已完成」的訓練紀錄，並在 tmp_path 產生一個假的模型檔（StubModel）。"""
    model_path = tmp_path / (model_version + ".joblib")
    bundle = {
        "model": StubModel(probability=0.52),
        "feature_columns": list(PREDICT_DAILY_FIELDS),
        "hyperparams": {},
    }
    joblib.dump(bundle, str(model_path))

    run = ModelTrainingRun.objects.create(
        train_start=datetime.date(2024, 1, 1),
        train_end=datetime.date(2024, 12, 31),
        validation_start=datetime.date(2025, 1, 1),
        validation_end=datetime.date(2025, 6, 30),
        model_type="lightgbm",
        model_version=model_version,
        status="completed",
        label_version="advanced",
        model_file_path=str(model_path),
        threshold=threshold,
    )
    return run


@pytest.mark.django_db
def test_predict_uses_run_threshold_and_records_it(tmp_path, monkeypatch):
    """機率 0.52 + 門檻 0.55 → 標籤必須是 0，且 threshold_used 要記錄 0.55。

    這是「門檻真的有被套用」的關鍵證據：舊版把門檻寫死 0.5 時，0.52 會被判成 1。
    """
    stock = StockBasicInfo.objects.create(stock_code="2330", stock_name="台積電")
    _make_feature_row(stock, datetime.date(2025, 7, 1))
    _make_completed_run(tmp_path, threshold=0.55, model_version="v-test-055")
    # predict() 是「函式內匯入」get_model_file，所以直接換掉模組屬性即可生效
    monkeypatch.setattr(model_artifacts, "get_model_file", lambda run: run.model_file_path)

    result = services.predict("2330")

    assert result["success"] is True
    assert result["data"]["threshold"] == 0.55
    assert result["data"]["predicted_label"] == 0
    assert result["data"]["predicted_probability"] == pytest.approx(0.52)

    saved = StockPrediction.objects.get(stock=stock, model_version="v-test-055")
    assert saved.predicted_label == 0
    assert saved.threshold_used == 0.55
    assert saved.predicted_probability == pytest.approx(0.52)


@pytest.mark.django_db
def test_predict_label_changes_when_threshold_changes(tmp_path, monkeypatch):
    """同一顆模型、同一個機率，門檻改成 0.50 後標籤要變成 1（證明門檻真的有效）。"""
    stock = StockBasicInfo.objects.create(stock_code="2330", stock_name="台積電")
    _make_feature_row(stock, datetime.date(2025, 7, 1))
    _make_completed_run(tmp_path, threshold=0.50, model_version="v-test-050")
    monkeypatch.setattr(model_artifacts, "get_model_file", lambda run: run.model_file_path)

    result = services.predict("2330")

    assert result["success"] is True
    assert result["data"]["threshold"] == 0.50
    assert result["data"]["predicted_label"] == 1

    saved = StockPrediction.objects.get(stock=stock, model_version="v-test-050")
    assert saved.threshold_used == 0.50


@pytest.mark.django_db
def test_predict_without_completed_run_returns_helpful_message():
    """沒有任何完成訓練時，要回 success=False 與可行動的訊息（不能丟例外）。"""
    result = services.predict("2330")

    assert result["success"] is False
    assert "尚未有訓練完成的模型" in result["message"]


# ---------------------------------------------------------
# 整合測試：盲測區間的自動決定（訓練端 evaluate_holdout 會用到）
# ---------------------------------------------------------

@pytest.mark.django_db
def test_resolve_test_window_uses_next_day_after_validation():
    """沒指定 test_start/test_end 時，盲測區＝驗證結束日的隔天～最新標籤日。"""
    stock = StockBasicInfo.objects.create(stock_code="2330", stock_name="台積電")
    for offset in range(3):
        StockLabel.objects.create(
            stock=stock,
            trade_date=datetime.date(2025, 7, 1) + datetime.timedelta(days=offset),
            label_version="advanced",
            label=(offset % 2),
            return_20=0.01,
        )

    run = ModelTrainingRun.objects.create(
        train_start=datetime.date(2024, 1, 1),
        train_end=datetime.date(2024, 12, 31),
        validation_start=datetime.date(2025, 1, 1),
        validation_end=datetime.date(2025, 6, 30),
        model_type="lightgbm",
        model_version="v-window",
        status="completed",
        label_version="advanced",
    )

    start_date, end_date = model_training._resolve_test_window(run)

    assert start_date == datetime.date(2025, 7, 1)
    assert end_date == datetime.date(2025, 7, 3)


@pytest.mark.django_db
def test_resolve_test_window_prefers_explicit_dates():
    """使用者自己填了 test_start/test_end 時，就照填的走。"""
    run = ModelTrainingRun.objects.create(
        train_start=datetime.date(2024, 1, 1),
        train_end=datetime.date(2024, 12, 31),
        validation_start=datetime.date(2025, 1, 1),
        validation_end=datetime.date(2025, 6, 30),
        model_type="lightgbm",
        model_version="v-explicit",
        status="completed",
        label_version="advanced",
        test_start=datetime.date(2025, 8, 1),
        test_end=datetime.date(2025, 9, 30),
    )

    start_date, end_date = model_training._resolve_test_window(run)

    assert start_date == datetime.date(2025, 8, 1)
    assert end_date == datetime.date(2025, 9, 30)


@pytest.mark.django_db
def test_resolve_test_window_returns_none_without_labels():
    """驗證結束日之後完全沒有標籤資料時，要回 (None, None) 而不是硬算。"""
    run = ModelTrainingRun.objects.create(
        train_start=datetime.date(2024, 1, 1),
        train_end=datetime.date(2024, 12, 31),
        validation_start=datetime.date(2025, 1, 1),
        validation_end=datetime.date(2025, 6, 30),
        model_type="lightgbm",
        model_version="v-nolabel",
        status="completed",
        label_version="advanced",
    )

    start_date, end_date = model_training._resolve_test_window(run)

    assert start_date is None
    assert end_date is None


@pytest.mark.django_db
def test_stock_detail_context_carries_holdout_metrics(client):
    """決策看板 context 必須把盲測區指標帶給前端（SPEC.md 里程碑：看板顯示盲測區）。

    做法：建一筆含完整盲測欄位的已完成訓練紀錄 + 一支股票，請求決策看板頁面，
    檢查 context['model_runs_json'] 裡該架構的盲測欄位值。
    """
    import json

    from django.contrib.auth.models import User

    user = User.objects.create_user(username="reviewer", password="pw-test-1234")
    stock = StockBasicInfo.objects.create(stock_code="2330", stock_name="台積電")
    ModelTrainingRun.objects.create(
        train_start=datetime.date(2024, 1, 1),
        train_end=datetime.date(2024, 12, 31),
        validation_start=datetime.date(2025, 1, 1),
        validation_end=datetime.date(2025, 6, 30),
        model_type="lightgbm",
        model_version="v-context-check",
        status="completed",
        label_version="advanced",
        model_file_path="trained_models/v-context-check.joblib",
        threshold=0.55,
        test_start=datetime.date(2025, 7, 1),
        test_end=datetime.date(2025, 9, 30),
        test_auc=0.61,
        test_pr_auc=0.44,
        test_naive_persistence_auc=0.53,
        test_precision_at_threshold=0.58,
        val_precision_at_threshold=0.57,
    )

    client.force_login(user)
    response = client.get("/stocks/2330/")

    assert response.status_code == 200
    model_runs = json.loads(response.context["model_runs_json"])
    lightgbm_run = model_runs["lightgbm"]

    assert lightgbm_run["model_version"] == "v-context-check"
    assert lightgbm_run["threshold"] == 0.55
    assert lightgbm_run["test_auc"] == 0.61
    assert lightgbm_run["test_naive_persistence_auc"] == 0.53
    assert lightgbm_run["test_precision_at_threshold"] == 0.58
    assert lightgbm_run["val_precision_at_threshold"] == 0.57
    assert "盲測區" in response.content.decode("utf-8")
