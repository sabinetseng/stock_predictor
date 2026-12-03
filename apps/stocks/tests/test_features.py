from django.test import TestCase
from apps.stocks.models import StockBasicInfo, StockPrice
from apps.stocks.services import build_daily_features
import datetime

class FeatureLookAheadTest(TestCase):
    def setUp(self):
        # Create a stock
        self.stock = StockBasicInfo.objects.create(stock_code="2330", stock_name="台積電")
        # Create a simple price series: increasing by 1 each day
        base_date = datetime.date(2025, 1, 1)
        self.base_len = 50  # number of days
        for i in range(self.base_len):
            date = base_date + datetime.timedelta(days=i)
            price = 100 + i  # simple increasing price
            StockPrice.objects.create(
                stock=self.stock,
                trade_date=date,
                open_price=price,
                high_price=price+1,
                low_price=price-1,
                close_price=price,
                adjusted_close=price,
                volume=1000,
            )

    def test_no_look_ahead_in_features(self):
        # Compute initial features
        build_daily_features(self.stock.stock_code)
        from apps.stocks.models import StockFeatureDaily
        # We'll check a few representative features: ma20_slope, rsi, macd, institutional_net_buy_ratio, excess_return_vs_benchmark
        feature_names = ['ma20_slope', 'rsi', 'macd', 'institutional_net_buy_ratio', 'excess_return_vs_benchmark']
        # Build a dict mapping date to tuple of feature values
        initial = {}
        for f in StockFeatureDaily.objects.filter(stock=self.stock).order_by('trade_date'):
            key = f.trade_date
            vals = tuple(getattr(f, fname) for fname in feature_names)
            initial[key] = vals
        # Now modify a future price: change the price of the last day to a very different value
        future_date = datetime.date(2025, 2, 19)  # last day in base_len=50 series (2025-01-01 + 49 days)
        sp = StockPrice.objects.get(stock=self.stock, trade_date=future_date)
        original_adj = sp.adjusted_close
        sp.adjusted_close = 9999.0  # extreme value
        sp.save()
        # Recompute features
        build_daily_features(self.stock.stock_code)
        # Compare features for dates before the changed date (should be unchanged)
        for f in StockFeatureDaily.objects.filter(stock=self.stock).order_by('trade_date'):
            if f.trade_date < future_date:
                key = f.trade_date
                cur = tuple(getattr(f, fname) for fname in feature_names)
                ini = initial.get(key)
                if ini is None:
                    self.fail(f"Missing initial data for date {key}")
                # Compare each component
                for idx, (cur_val, ini_val) in enumerate(zip(cur, ini)):
                    # Use almost equal to avoid floating point issues
                    self.assertAlmostEqual(cur_val, ini_val, places=7,
                                           msg=f"Feature {feature_names[idx]} changed for date {key} after future price change")
            # For dates >= future_date, we don't check (they may change)
        # Also we can optionally check that at least one feature changed on or after the changed date
        # (not required for the test, but we can note)
