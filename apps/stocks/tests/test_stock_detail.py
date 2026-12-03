from django.test import TestCase
from apps.stocks.models import StockBasicInfo, ModelTrainingRun
import datetime

class StockDetailViewTest(TestCase):
    def test_stock_detail_context_carries_holdout_metrics(self):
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
        print("Created run id:", run.id)
        print("run.status:", run.status)
        print("run.model_file_path:", repr(run.model_file_path))
        # Debug: see what the view's query would return
        qs = ModelTrainingRun.objects.filter(status="completed").exclude(model_file_path="").order_by("model_type", "-completed_at")
        print("QS count:", qs.count())
        for r in qs:
            print(f"  id={r.id} type={r.model_type} ver={r.model_version} stocks={r.stock_codes} file={r.model_file_path}")
        from django.test import Client
        client = Client()
        from django.urls import reverse
        url = reverse('stocks:detail', kwargs={'stock_code': stock.stock_code})
        resp = client.get(url)
        print("Response status:", resp.status_code)
        # Debug context
        model_runs = resp.context.get('model_runs')
        if model_runs is None and resp.context:
            if isinstance(resp.context, (list, tuple)):
                for ctx in resp.context:
                    if isinstance(ctx, dict):
                        mr = ctx.get('model_runs')
                        if mr is not None:
                            model_runs = mr
                            break
            else:
                try:
                    model_runs = resp.context[0].get('model_runs')
                except Exception:
                    pass
        print("model_runs:", model_runs)
        self.assertEqual(resp.status_code, 200)

        # Check context
        self.assertIsNotNone(model_runs)
        self.assertIn('lightgbm', model_runs)
        run_data = model_runs['lightgbm']
        self.assertEqual(run_data['model_version'], 'test-blind')
        self.assertAlmostEqual(run_data['test_auc'], 0.6944)
        self.assertAlmostEqual(run_data['test_naive_fixed_auc'], 0.5)
        self.assertIn('盲測區', resp.content.decode('utf-8'))
