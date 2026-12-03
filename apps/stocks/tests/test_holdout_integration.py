"""
盲測區評估的「整合測試」：真的連資料庫組資料、真的訓練一個小模型。

單元測試（test_holdout_eval.py）已經驗證公式與流程；這裡要確認的是
「模組串起來能不能動」：
    Django ORM → model_training._load_dataset() → 真的 LightGBM 模型
    → evaluate_holdout() → 寫進 ModelTrainingRun 的盲測欄位

資料量刻意做得極小（40 個日期、1 支股票），跑起來幾秒鐘就好；
pytest-django 會用獨立的測試資料庫，不會動到正式資料，也不會連外網。
"""
import datetime

import lightgbm as lgb
import pytest

from apps.stocks import model_training
from apps.stocks.models import (
    ModelTrainingRun, StockBasicInfo, StockFeatureDaily, StockLabel,
)

# 與 services.predict 的 daily_field_names 同一份清單（日頻特徵必須齊全）
DAILY_FIELDS = [
    "ma20_slope", "ma60_slope", "rsi", "macd",
    "institutional_net_buy_ratio", "margin_usage_ratio",
    "excess_return_vs_benchmark", "beta_vs_benchmark",
    "usd_twd_change_rate", "sox_change_rate", "vix_level_percentile", "vix_change_rate",
    "inst_net_buy_20d", "inst_accel", "margin_mom",
    "bias_ma20", "bias_ma60", "vol_ratio_5_20", "volatility_20d",
    "rsi_diff_3d", "rsi_monthly", "macd_monthly",
    "sox_mom", "rs_vs_sox", "usd_twd", "vix",
]

DATASET_START = datetime.date(2025, 1, 1)
DATASET_DAYS = 40
# 前 30 天當訓練區、後 10 天當盲測區（validation_end 之後即為盲測區）
TRAIN_DAYS = 30


def _build_dataset(stock, days=DATASET_DAYS):
    """建立 days 天的特徵與標籤；標籤照日期交替 0/1（兩類都有，AUC 才算得出來）。"""
    for offset in range(days):
        trade_date = DATASET_START + datetime.timedelta(days=offset)

        feature_values = {}
        for field_name in DAILY_FIELDS:
            feature_values[field_name] = 1.0 + offset * 0.01
        StockFeatureDaily.objects.create(stock=stock, trade_date=trade_date, **feature_values)

        StockLabel.objects.create(
            stock=stock,
            trade_date=trade_date,
            label_version="advanced",
            label=(offset % 2),
            return_20=0.01,
        )


def _make_run(validation_end):
    """建立一筆訓練紀錄（盲測區會由 validation_end 自動推算）。"""
    return ModelTrainingRun.objects.create(
        train_start=DATASET_START,
        train_end=DATASET_START + datetime.timedelta(days=TRAIN_DAYS - 1),
        validation_start=DATASET_START,
        validation_end=validation_end,
        model_type="lightgbm",
        model_version="v-integration",
        status="completed",
        label_version="advanced",
        n_repeats=1,
    )


@pytest.mark.django_db
def test_evaluate_holdout_with_real_database_and_model():
    """用真實資料庫資料 + 真實 LightGBM 模型跑完整個盲測評估流程。"""
    stock = StockBasicInfo.objects.create(stock_code="2330", stock_name="台積電")
    _build_dataset(stock)

    validation_end = DATASET_START + datetime.timedelta(days=TRAIN_DAYS - 1)
    run = _make_run(validation_end)

    # 用「訓練區」的資料實際訓練一個小模型（模擬 run_training 產出的 split_model）
    train_df, used_cols, _ = model_training._load_dataset(
        run.train_start, run.train_end, None, run.label_version,
    )
    assert len(train_df) == TRAIN_DAYS
    model = lgb.LGBMClassifier(n_estimators=10, verbose=-1)
    model.fit(train_df[used_cols], train_df["label"])

    result = model_training.evaluate_holdout(run, model, used_cols, 0.5)

    # 盲測區 = validation_end 隔天起算的最後 10 天
    assert result["available"] is True
    assert result["test_start"] == "2025-01-31"
    assert result["test_end"] == "2025-02-09"
    assert result["n_test"] == 10

    # 模型指標都有算出來（交替標籤下 AUC 大約 0.5，重點是流程要能跑完）
    assert result["metrics"]["auc"] is not None
    assert result["metrics"]["accuracy"] is not None

    # 天真基準線：固定預測恆為 0.5；時間序 naïve 少一天（盲測區第一天沒有前一天）
    assert result["naive"]["fixed_auc"] == 0.5
    assert result["naive"]["persistence_auc"] is not None
    assert result["naive"]["n_common"] == 9

    # precision @ 門檻要有值且落在合法範圍
    assert result["precision_at_threshold"]["threshold"] == 0.5
    assert 0.0 <= result["precision_at_threshold"]["value"] <= 1.0
    assert isinstance(result["compare"]["beats_both"], bool)


@pytest.mark.django_db
def test_holdout_fields_can_be_saved_and_read_back():
    """新增的盲測欄位要能正確寫入資料庫並讀回來（驗收標準 1 的欄位存在性）。"""
    run = _make_run(DATASET_START + datetime.timedelta(days=TRAIN_DAYS - 1))
    run.test_start = datetime.date(2025, 1, 31)
    run.test_end = datetime.date(2025, 2, 9)
    run.test_auc = 0.61
    run.test_pr_auc = 0.44
    run.test_accuracy = 0.55
    run.test_precision = 0.52
    run.test_recall = 0.48
    run.test_naive_fixed_auc = 0.5
    run.test_naive_persistence_auc = 0.53
    run.val_precision_at_threshold = 0.57
    run.test_precision_at_threshold = 0.58
    run.threshold = 0.55
    run.save()

    reloaded = ModelTrainingRun.objects.get(id=run.id)

    assert reloaded.test_start == datetime.date(2025, 1, 31)
    assert reloaded.test_end == datetime.date(2025, 2, 9)
    assert reloaded.test_auc == 0.61
    assert reloaded.test_naive_fixed_auc == 0.5
    assert reloaded.test_naive_persistence_auc == 0.53
    assert reloaded.val_precision_at_threshold == 0.57
    assert reloaded.test_precision_at_threshold == 0.58
    assert reloaded.threshold == 0.55

import pytest

@pytest.mark.django_db
def test_stock_detail_context_carries_holdout_metrics():
    from django.test import Client
    from django.urls import reverse
    from apps.stocks.models import StockBasicInfo, ModelTrainingRun
    import datetime

    # Create a dummy stock
    stock = StockBasicInfo.objects.create(stock_code="2330", stock_name="台積電")

    # Create a training run with holdout metrics
    run = ModelTrainingRun.objects.create(
        stock_codes="2330",
        model_type="lightgbm",
        model_version="test-blind",
        label_version="mvp",
        train_start=datetime.date(2024, 1, 1),
        train_end=datetime.date(2024, 12, 31),
        validation_start=datetime.date(2025, 1, 1),
        validation_end=datetime.date(2025, 6, 30),
        test_start=datetime.date(2025, 1, 31),
        test_end=datetime.date(2025, 2, 9),
        test_auc=0.6944,
        test_pr_auc=0.7389,
        test_accuracy=0.62,
        test_precision=0.62,
        test_recall=1.0,
        test_naive_fixed_auc=0.5,
        test_naive_persistence_auc=0.8353,
        val_precision_at_threshold=0.55,
        test_precision_at_threshold=0.62,
        threshold=0.50,
        status="completed",
        model_file_path="/tmp/fake.joblib",
    )

    client = Client()
    url = reverse('stocks:detail', kwargs={'stock_code': stock.stock_code})
    resp = client.get(url)
    assert resp.status_code == 200

    # Check context
    assert resp.context is not None
    # Handle possible list of contexts
    model_runs = resp.context.get('model_runs')
    if model_runs is None and isinstance(resp.context, (list, tuple)):
        for ctx in resp.context:
            if isinstance(ctx, dict):
                mr = ctx.get('model_runs')
                if mr is not None:
                    model_runs = mr
                    break
    if model_runs is None and resp.context:
        try:
            model_runs = resp.context[0].get('model_runs')
        except Exception:
            pass
    assert model_runs is not None
    assert 'lightgbm' in model_runs
    run_data = model_runs['lightgbm']
    assert run_data['model_version'] == 'test-blind'
    assert abs(run_data['test_auc'] - 0.6944) < 1e-9
    assert abs(run_data['test_naive_fixed_auc'] - 0.5) < 1e-9
    # Additionally, we can check that the rendered page contains the expected values
    content = resp.content.decode('utf-8')
    assert "盲測區" in content
    assert 'test-blind' in content
    assert '0.6944' in content
    assert '0.5' in content
