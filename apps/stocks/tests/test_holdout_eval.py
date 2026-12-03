"""
盲測區評估與天真基準線的單元測試。

對應 SPEC.md 功能需求 3 與驗收標準 1~3（DIAGNOSIS.md 缺口 1~3）。

這裡只測「純函式」：不連資料庫、不真的訓練模型、不呼叫任何外部 API，
所以每次執行都會得到完全相同的結果（可重複執行，適合當回歸測試）。
需要資料庫的整合測試另外放在 test_prediction_threshold.py。
"""
import numpy as np
import pandas as pd

from apps.stocks import model_training


class FakeRun:
    """假的 ModelTrainingRun：只要能讀到評估需要的欄位就好，不需要資料庫。"""

    def __init__(self, threshold=0.5, test_start=None, test_end=None, stock_codes=""):
        self.threshold = threshold
        self.test_start = test_start
        self.test_end = test_end
        self.stock_codes = stock_codes
        self.label_version = "advanced"
        self.train_start = None
        self.validation_end = None


class FakeTreeModel:
    """假的樹模型：predict_proba 依「建立時給定的機率」回傳，方便驗證流程。"""

    def __init__(self, probabilities):
        self.probabilities = list(probabilities)

    def predict_proba(self, x):
        proba = np.asarray(self.probabilities, dtype=float)
        return np.column_stack([1.0 - proba, proba])


class FakeSequenceModel:
    """假的序列模型（模擬 TFT）：記錄收到幾列，用來確認是送整段資料而非只有盲測區。"""

    requires_sequence = True

    def __init__(self):
        self.received_rows = None

    def predict_proba(self, frame):
        self.received_rows = len(frame)
        proba = np.linspace(0.1, 0.9, len(frame))
        return np.column_stack([1.0 - proba, proba])


# ---------------------------------------------------------
# _stock_codes_of：把逗號分隔的股票代碼字串轉成清單
# ---------------------------------------------------------

def test_stock_codes_of_empty_string_means_all_stocks():
    """空字串代表「資料庫內全部股票」，必須回 None 而不是空清單。"""
    assert model_training._stock_codes_of(FakeRun(stock_codes="")) is None


def test_stock_codes_of_splits_and_trims():
    """逗號分隔且含空白時，要去除空白並保留順序。"""
    run = FakeRun(stock_codes="2330, 2317 ,2454")
    assert model_training._stock_codes_of(run) == ["2330", "2317", "2454"]


def test_stock_codes_of_only_commas_is_none():
    """只有逗號（沒有任何代碼）也應該視為「全部股票」。"""
    assert model_training._stock_codes_of(FakeRun(stock_codes=", ,")) is None

# ---------------------------------------------------------
# _safe_auc：AUC 的防呆
# ---------------------------------------------------------

def test_safe_auc_returns_none_for_single_class():
    """只有單一類別時算不出 AUC，必須回 None（不能丟例外中斷評估）。"""
    assert model_training._safe_auc([1, 1, 1], [0.2, 0.5, 0.9]) is None


def test_safe_auc_returns_none_for_empty_input():
    """空資料也要回 None。"""
    assert model_training._safe_auc([], []) is None


def test_safe_auc_perfect_ranking_is_one():
    """分數與標籤完全同向時 AUC 應為 1.0。"""
    assert model_training._safe_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


# ---------------------------------------------------------
# _metrics_at_threshold：門檻 0/1 化後的指標
# ---------------------------------------------------------

def test_metrics_at_threshold_known_numbers():
    """用手算得出來的例子驗證 accuracy / precision / recall。

    標籤 = [1, 1, 0, 0]，機率 = [0.9, 0.4, 0.3, 0.2]，門檻 0.5：
    預測 = [1, 0, 0, 0] → accuracy = 3/4、precision = 1/1、recall = 1/2
    """
    metrics = model_training._metrics_at_threshold([1, 1, 0, 0], [0.9, 0.4, 0.3, 0.2], 0.5)

    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5


def test_metrics_at_threshold_uses_greater_or_equal():
    """機率「剛好等於門檻」時要算成 1（>= 門檻），與 predict 端規則一致。"""
    metrics = model_training._metrics_at_threshold([1], [0.55], 0.55)

    assert metrics["accuracy"] == 1.0
    assert metrics["recall"] == 1.0


def test_metrics_at_threshold_no_positive_prediction_precision_is_zero():
    """完全沒有預測為正時 precision 記 0（不能是 NaN，否則前端顯示會壞掉）。"""
    metrics = model_training._metrics_at_threshold([1, 1], [0.1, 0.2], 0.9)

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0


# ---------------------------------------------------------
# _naive_persistence_scores：時間序 naïve 基準線
# ---------------------------------------------------------

def test_naive_persistence_does_not_leak_across_stocks():
    """每支股票各自往前平移一天，A 股票的標籤不可污染 B 股票。"""
    frame = pd.DataFrame({
        "stock_code": ["2330", "2330", "2330", "2317", "2317", "2317"],
        "trade_date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"] * 2),
        "label": [0, 1, 1, 1, 0, 0],
    })

    scores = model_training._naive_persistence_scores(frame)

    expected = [np.nan, 0.0, 1.0, np.nan, 1.0, 0.0]
    for got, want in zip(scores.tolist(), expected):
        if np.isnan(want):
            assert np.isnan(got)
        else:
            assert got == want


def test_naive_persistence_keeps_original_index():
    """輸入順序被打亂時，回傳的 Series 仍要對回原本的列（不能錯位）。"""
    frame = pd.DataFrame({
        "stock_code": ["2330", "2330", "2330"],
        "trade_date": pd.to_datetime(["2025-01-06", "2025-01-02", "2025-01-03"]),
        "label": [1, 0, 1],
    })

    scores = model_training._naive_persistence_scores(frame)

    # 依時間排序後為 (01-02 label=0)、(01-03 label=1)、(01-06 label=1)，
    # 平移一天後：01-02→NaN、01-03→0、01-06→1
    assert np.isnan(scores.loc[frame.index[1]])
    assert scores.loc[frame.index[2]] == 0.0
    assert scores.loc[frame.index[0]] == 1.0


# ---------------------------------------------------------
# _predict_scores_on_subset：樹模型與序列模型的推論方式
# ---------------------------------------------------------

def test_predict_scores_on_subset_tree_model_returns_aligned_series():
    """樹模型：只送被挑中的列，回傳的 Series 索引要與子集合一致。"""
    frame = pd.DataFrame({
        "stock_code": ["2330", "2330", "2317"],
        "trade_date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-02"]),
        "f1": [1.0, 2.0, 3.0],
    })
    subset = frame.iloc[[0, 2]]
    model = FakeTreeModel([0.7, 0.9])

    scores = model_training._predict_scores_on_subset(model, frame, subset, ["f1"])

    assert list(scores.index) == list(subset.index)
    assert scores.tolist() == [0.7, 0.9]


def test_predict_scores_on_subset_sequence_model_uses_full_frame():
    """序列模型（TFT）：必須送整段資料暖視窗，但只回傳子集合那幾列。

    排序很重要：TFT 需要「逐股時間正序」的輸入，所以實作會先依
    stock_code / trade_date 排序再推論，最後才把機率依「原始索引」對回去。
    這裡的假模型固定依「排序後的列序」回傳 [0.1, 0.5, 0.9]，
    排序後三列為 (2317, 01-02)、(2330, 01-02)、(2330, 01-03)，
    所以子集合（原始第 0 列 = 2330/01-02、第 2 列 = 2317/01-02）
    拿到的機率應該是 [0.5, 0.1]（不是 [0.1, 0.9]）。
    """
    frame = pd.DataFrame({
        "stock_code": ["2330", "2330", "2317"],
        "trade_date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-02"]),
        "f1": [1.0, 2.0, 3.0],
    })
    subset = frame.iloc[[0, 2]]
    model = FakeSequenceModel()

    scores = model_training._predict_scores_on_subset(model, frame, subset, ["f1"])

    assert model.received_rows == 3          # 收到整段（不是只有 2 列）
    assert list(scores.index) == list(subset.index)
    assert scores.tolist() == [0.5, 0.1]     # 依原始索引取回對應機率



# ---------------------------------------------------------
# evaluate_holdout：整體評估（資料來源用 monkeypatch 假造，不連資料庫）
# ---------------------------------------------------------

def _fake_eval_frame():
    """造一段 6 筆的假資料：盲測區取最後 4 筆。"""
    frame = pd.DataFrame({
        "stock_code": ["2330"] * 6,
        "trade_date": pd.to_datetime([
            "2025-01-02", "2025-01-03", "2025-01-06",
            "2025-01-07", "2025-01-08", "2025-01-09",
        ]),
        "label": [1, 0, 1, 0, 1, 1],
        "f1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    })
    return frame


def test_evaluate_holdout_compares_with_naive_baselines(monkeypatch):
    """盲測區指標、天真基準線與對照結果都要正確（SPEC.md 驗收標準 1~3）。"""
    frame = _fake_eval_frame()
    monkeypatch.setattr(model_training, "_load_dataset", lambda *a, **k: (frame, ["f1"], []))
    monkeypatch.setattr(
        model_training, "_resolve_test_window",
        lambda run: (pd.Timestamp("2025-01-06").date(), pd.Timestamp("2025-01-09").date()),
    )

    # 盲測區 4 筆的實際標籤 = [1, 0, 1, 1]，刻意讓機率與標籤完全同向（AUC = 1.0）
    model = FakeTreeModel([0.6, 0.05, 0.7, 0.9])
    result = model_training.evaluate_holdout(FakeRun(threshold=0.5), model, ["f1"], 0.5)

    assert result["available"] is True
    assert result["test_start"] == "2025-01-06"
    assert result["test_end"] == "2025-01-09"
    assert result["n_test"] == 4
    assert result["metrics"]["auc"] == 1.0
    assert result["metrics"]["accuracy"] == 1.0
    assert result["precision_at_threshold"]["value"] == 1.0
    assert result["precision_at_threshold"]["n_positive_pred"] == 3

    # 時間序 naïve：盲測區第一筆沒有前一天 → 只能比 3 筆
    # 這 3 筆的標籤 = [0, 1, 1]、naïve 分數 = [1, 0, 1] → AUC = 0.25
    assert result["naive"]["n_common"] == 3
    assert result["naive"]["fixed_auc"] == 0.5
    assert result["naive"]["persistence_auc"] == 0.25

    # 模型（共同樣本上 AUC = 1.0）贏過兩種基準線
    assert result["compare"]["auc_minus_fixed"] == 0.5
    assert result["compare"]["auc_minus_persistence"] == 0.75
    assert result["compare"]["beats_both"] is True


def test_evaluate_holdout_reports_failure_without_test_window(monkeypatch):
    """決定不出盲測區間時，要回 available=False 並說明原因（不能丟例外）。"""
    monkeypatch.setattr(model_training, "_resolve_test_window", lambda run: (None, None))

    result = model_training.evaluate_holdout(FakeRun(), FakeTreeModel([0.5]), ["f1"], 0.5)

    assert result["available"] is False
    assert "無法決定盲測區間" in result["reason"]


def test_evaluate_holdout_reports_failure_when_window_has_no_rows(monkeypatch):
    """盲測區間內沒有任何樣本時，也要回 available=False 並說明原因。"""
    frame = _fake_eval_frame()
    monkeypatch.setattr(model_training, "_load_dataset", lambda *a, **k: (frame, ["f1"], []))
    monkeypatch.setattr(
        model_training, "_resolve_test_window",
        lambda run: (pd.Timestamp("2026-01-01").date(), pd.Timestamp("2026-01-31").date()),
    )

    result = model_training.evaluate_holdout(FakeRun(), FakeTreeModel([0.5]), ["f1"], 0.5)

    assert result["available"] is False
    assert "沒有可用樣本" in result["reason"]


def test_evaluate_holdout_failure_when_dataset_empty(monkeypatch):
    """完全沒有特徵／標籤資料時，要回 available=False 並提示先跑 build_features。"""
    monkeypatch.setattr(model_training, "_load_dataset", lambda *a, **k: (pd.DataFrame(), [], []))
    monkeypatch.setattr(
        model_training, "_resolve_test_window",
        lambda run: (pd.Timestamp("2025-01-06").date(), pd.Timestamp("2025-01-09").date()),
    )

    result = model_training.evaluate_holdout(FakeRun(), FakeTreeModel([0.5]), ["f1"], 0.5)

    assert result["available"] is False
    assert "build_features" in result["reason"]

