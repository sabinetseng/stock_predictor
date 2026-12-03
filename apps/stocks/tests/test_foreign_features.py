"""
純外資籌碼特徵的單元測試。

這一組測試只驗證「計算邏輯」是否正確，不需要資料庫、不需要網路：
compute_foreign_chip_features 與它的三個輔助函式，需要的資料全部都從參數傳入。

最關鍵的測試是 test_t_day_feature_ignores_t_day_chip_data：
外資買賣超是收盤後才公布的，若 T 日這列偷用了 T 日的外資數字，就是 look-ahead。
"""
import pandas as pd
from django.test import SimpleTestCase

from apps.stocks import services
from apps.stocks.model_training import (
    FEATURE_CATEGORIES,
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
)


def build_chip_frame(foreign_values, trust_values, volume_values):
    """
    建立 compute_foreign_chip_features 需要的籌碼 DataFrame。

    參數：
        foreign_values：外資買賣超序列（張）
        trust_values：投信買賣超序列（張）
        volume_values：成交量序列（張）
    回傳：pandas DataFrame，含 trade_date / foreign_net_buy / trust_net_buy / volume
    """
    dates = pd.date_range("2025-01-01", periods=len(foreign_values), freq="D")
    return pd.DataFrame({
        "trade_date": dates,
        "foreign_net_buy": foreign_values,
        "trust_net_buy": trust_values,
        "volume": volume_values,
    })


class ForeignChipLagTest(SimpleTestCase):
    """驗證「公告時差」：T 日的特徵只能用 T-1 日（含）以前的籌碼。"""

    def setUp(self):
        # 25 天，外資每天都買超 100 張、投信買超 10 張、成交量 1000 張
        self.row_count = 25
        self.base_frame = build_chip_frame(
            foreign_values=[100] * self.row_count,
            trust_values=[10] * self.row_count,
            volume_values=[1000] * self.row_count,
        )
        self.original = services.compute_foreign_chip_features(self.base_frame, lag_days=1)

    def test_t_day_feature_ignores_t_day_chip_data(self):
        """
        把最後一天（index 24）的外資值改成極端大，
        所有「現有」的特徵列都不應該改變——因為那天的是未來資料，還沒公布。
        """
        changed_frame = self.base_frame.copy()
        changed_frame.loc[self.row_count - 1, "foreign_net_buy"] = 999999
        after = services.compute_foreign_chip_features(changed_frame, lag_days=1)

        check_columns = ["foreign_volume_share", "foreign_net_buy_ratio_5d", "foreign_buy_streak_strength"]
        for column in check_columns:
            for index in range(self.row_count):
                original_value = self.original.loc[index, column]
                after_value = after.loc[index, column]
                if pd.isna(original_value):
                    self.assertTrue(
                        pd.isna(after_value),
                        f"{column} 第 {index} 列原本是缺值，改動未來資料後不該變成有值",
                    )
                else:
                    self.assertAlmostEqual(
                        original_value,
                        after_value,
                        places=9,
                        msg=f"{column} 第 {index} 列被「當天尚未公布」的外資資料影響了（look-ahead）",
                    )

    def test_previous_day_chip_data_does_change_next_day_feature(self):
        """
        改倒數第二天（index 23）的外資值，
        「最後一天」的特徵應該要改變（因為最後一天看得到倒數第二天的資料）。
        這是上一項測試的對照組，確保平移邏輯不是「整欄都不動」的假通過。
        """
        changed_frame = self.base_frame.copy()
        changed_frame.loc[self.row_count - 2, "foreign_net_buy"] = 999999
        after = services.compute_foreign_chip_features(changed_frame, lag_days=1)

        # 最後一天應該被影響
        self.assertNotAlmostEqual(
            self.original.loc[self.row_count - 1, "foreign_volume_share"],
            after.loc[self.row_count - 1, "foreign_volume_share"],
            places=9,
        )
        # 倒數第二天自己不受影響（它看的是更前一天）
        self.assertAlmostEqual(
            self.original.loc[self.row_count - 2, "foreign_volume_share"],
            after.loc[self.row_count - 2, "foreign_volume_share"],
            places=9,
        )

    def test_volume_share_known_number(self):
        """外資當日買超佔成交量比例：250 張 / 1000 張 = 25%，且出現在「隔一天」那列。"""
        frame = build_chip_frame(
            foreign_values=[250, 0, 0],
            trust_values=[0, 0, 0],
            volume_values=[1000, 1000, 1000],
        )
        result = services.compute_foreign_chip_features(frame, lag_days=1)

        # 第 0 列沒有前一天資料 → 缺值
        self.assertTrue(pd.isna(result.loc[0, "foreign_volume_share"]))
        # 第 1 列看到第 0 列的外資 250 張 / 成交量 1000 張 → 25.0
        self.assertAlmostEqual(result.loc[1, "foreign_volume_share"], 25.0, places=6)

    def test_ratio_5d_known_number(self):
        """近5日買超佔比：前 5 天各買 100 張、成交 1000 張 → 500/5000 = 10%。"""
        frame = build_chip_frame(
            foreign_values=[100] * 6,
            trust_values=[0] * 6,
            volume_values=[1000] * 6,
        )
        result = services.compute_foreign_chip_features(frame, lag_days=1)

        # 第 5 列（index 5）的 5 日窗格 = index 0..4 的平移值 → 剛好滿 5 筆
        self.assertAlmostEqual(result.loc[5, "foreign_net_buy_ratio_5d"], 10.0, places=6)

    def test_missing_chip_day_is_filled_with_last_known_value(self):
        """
        某一天籌碼來源缺漏時，應沿用「最近一次已公布」的數值，
        否則缺值會沿著 rolling 窗格污染後面約 20 列。
        """
        frame = build_chip_frame(
            foreign_values=[100, float("nan"), 200, 300, 400],
            trust_values=[0, 0, 0, 0, 0],
            volume_values=[1000, 1000, 1000, 1000, 1000],
        )
        result = services.compute_foreign_chip_features(frame, lag_days=1)

        # index 2 看到的是 index 1（缺漏）→ 應該沿用 index 0 的 100 張
        self.assertAlmostEqual(result.loc[2, "foreign_volume_share"], 10.0, places=6)

    def test_latest_price_day_still_has_value_when_today_chip_not_published(self):
        """
        實務情境：今天（最後一列）的籌碼還沒公布。
        因為特徵是看「前一個交易日」，所以最後一列仍然算得出來，
        使用者不必退回到更早的日期才能取得預測。
        """
        frame = build_chip_frame(
            foreign_values=[100, 100, 100, 100, float("nan")],
            trust_values=[0, 0, 0, 0, 0],
            volume_values=[1000, 1000, 1000, 1000, 1000],
        )
        result = services.compute_foreign_chip_features(frame, lag_days=1)

        self.assertFalse(pd.isna(result.loc[4, "foreign_volume_share"]))
        self.assertAlmostEqual(result.loc[4, "foreign_volume_share"], 10.0, places=6)

    def test_fill_can_be_turned_off(self):
        """關閉補值時，缺漏那天對應的下一列就是缺值（保留原始語意）。"""
        frame = build_chip_frame(
            foreign_values=[100, float("nan"), 200],
            trust_values=[0, 0, 0],
            volume_values=[1000, 1000, 1000],
        )
        result = services.compute_foreign_chip_features(
            frame, lag_days=1, fill_missing_with_last_known=False
        )
        self.assertTrue(pd.isna(result.loc[2, "foreign_volume_share"]))


class ConsecutiveStreakTest(SimpleTestCase):
    """驗證連續買超天數與累計張數的計算。"""

    def setUp(self):
        self.values = pd.Series([3, 5, -2, -4, -1, 7])

    def test_streak_lengths(self):
        lengths = services._consecutive_streak_lengths(self.values)
        self.assertEqual(list(lengths), [1, 2, -1, -2, -3, 1])

    def test_streak_sums(self):
        sums = services._consecutive_streak_sums(self.values)
        self.assertEqual(list(sums), [3, 8, -2, -6, -7, 7])

    def test_zero_breaks_the_streak(self):
        """當日買賣超為 0 代表沒有動作，連續紀錄應該中斷。"""
        values = pd.Series([5, 5, 0, 5])
        lengths = services._consecutive_streak_lengths(values)
        self.assertEqual(list(lengths), [1, 2, 0, 1])

    def test_missing_value_breaks_the_streak(self):
        """缺值也應該視為中斷，不能誤判成延續。"""
        values = pd.Series([5, float("nan"), 5])
        lengths = services._consecutive_streak_lengths(values)
        self.assertEqual(list(lengths), [1, 0, 1])


class ForeignTrustDivergenceTest(SimpleTestCase):
    """驗證外資與投信的背離計算。"""

    def test_divergence_sign_and_strength(self):
        foreign = pd.Series([1000.0, -1000.0, 1000.0, 1000.0, 0.0])
        trust = pd.Series([-500.0, 500.0, 200.0, -1000.0, 300.0])
        divergence = services._foreign_trust_divergence(foreign, trust)

        # 外資買 1000、投信賣 500 → 背離，方向取外資 → 正，強度 500/1000 = 0.5
        self.assertAlmostEqual(divergence[0], 0.5, places=6)
        # 外資賣 1000、投信買 500 → 負 0.5
        self.assertAlmostEqual(divergence[1], -0.5, places=6)
        # 兩邊都買（同向）→ 0
        self.assertAlmostEqual(divergence[2], 0.0, places=6)
        # 外資買 1000、投信賣 1000 → 完全背離，強度 1.0
        self.assertAlmostEqual(divergence[3], 1.0, places=6)
        # 外資沒有動作 → 0
        self.assertAlmostEqual(divergence[4], 0.0, places=6)

    def test_divergence_is_nan_when_either_side_missing(self):
        foreign = pd.Series([float("nan"), 100.0])
        trust = pd.Series([100.0, float("nan")])
        divergence = services._foreign_trust_divergence(foreign, trust)
        self.assertTrue(pd.isna(divergence[0]))
        self.assertTrue(pd.isna(divergence[1]))


class ForeignZScoreTest(SimpleTestCase):
    """驗證 z-score 在歷史不足時給缺值，而不是給 0（避免餵錯誤訊號給模型）。"""

    def test_zscore_is_missing_before_enough_history(self):
        row_count = 70
        frame = build_chip_frame(
            foreign_values=[(index + 1) * 10 for index in range(row_count)],
            trust_values=[0] * row_count,
            volume_values=[1000] * row_count,
        )
        result = services.compute_foreign_chip_features(frame, lag_days=1)

        # 第 30 列的窗格只有約 30 筆，不到 60 筆 → 缺值
        self.assertTrue(pd.isna(result.loc[30, "foreign_net_buy_zscore_60d"]))
        # 第 60 列（平移後窗格剛好滿 60 筆）→ 應該有值
        self.assertFalse(pd.isna(result.loc[60, "foreign_net_buy_zscore_60d"]))


class ForeignFeatureRegistrationTest(SimpleTestCase):
    """驗證 8 個新特徵已正確註冊到訓練端（清單／中文說明／分類三者齊備）。"""

    def test_all_foreign_columns_are_registered(self):
        self.assertEqual(len(services.FOREIGN_FEATURE_COLUMNS), 8)

        for column in services.FOREIGN_FEATURE_COLUMNS:
            self.assertIn(column, FEATURE_COLUMNS, f"{column} 未加入訓練特徵清單")
            self.assertIn(column, FEATURE_DESCRIPTIONS, f"{column} 缺少中文說明")

        categorized = []
        for _, columns in FEATURE_CATEGORIES:
            categorized.extend(columns)
        for column in services.FOREIGN_FEATURE_COLUMNS:
            self.assertIn(column, categorized, f"{column} 未列入任何特徵分類")

    def test_feature_list_has_no_duplicates(self):
        self.assertEqual(len(FEATURE_COLUMNS), len(set(FEATURE_COLUMNS)))

