"""Synthetic timing and universe checks for continuous spread targets."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data


CFG = json.loads(data.PROTOCOL.read_bytes())


class ContinuousSpreadDataTests(unittest.TestCase):
    def setUp(self):
        # Before 2023, the archived panel can contain only one of five sectors.
        self.days = pd.bdate_range("2020-01-02", periods=8).delete(3)
        self.prices = pd.DataFrame({
            "trade_date": self.days,
            "symbol": "S",
            "open": [25., 100., 110., 120., 100., 96., 102.],
            "close": [35., 110., 101., 119., 103., 107., 158.],
        })
        self.prices = pd.concat([
            self.prices, self.prices.assign(symbol="E", open=50., close=51.)
        ], ignore_index=True)
        self.signals = pd.DataFrame({
            "stock": ["S"], "benchmark": ["E"], "rolling_beta": [1.5],
            "forecast_date": self.days[1], "asof_session": self.days[0],
        })

    def test_fixed_shares_and_official_sessions(self):
        result = data.attach_target(self.signals, self.prices, self.days)
        self.assertAlmostEqual(result.actual_return.iloc[0], .07 - 1.5 * .02)
        self.assertEqual(result.end_date.iloc[0], self.days[5])
        # Intermediate marks and nights outside the holding window are not endpoints.
        alt = self.prices.copy()
        alt.loc[0, "close"] = 60.
        alt.loc[3, ["open", "close"]] = [50., 120.]
        alt.loc[6, "open"] = 95.
        pd.testing.assert_frame_equal(result, data.attach_target(self.signals, alt, self.days))

    def test_data_missing_inside_holding_or_alignment_errors_fail(self):
        with self.assertRaisesRegex(ValueError, "missing stock mark"):
            data.attach_target(self.signals, self.prices.drop(index=3), self.days)
        with self.assertRaisesRegex(ValueError, "future market features"):
            data.attach_target(self.signals.assign(asof_session=self.days[1]), self.prices, self.days)
        with self.assertRaisesRegex(ValueError, "holding window"):
            data.attach_target(self.signals.assign(forecast_date=self.days[3]), self.prices, self.days)
        with self.assertRaisesRegex(ValueError, "Missing benchmark"):
            data.attach_target(self.signals.assign(benchmark="Z"), self.prices, self.days)

    def test_features_are_nested_without_news_or_labels(self):
        for estimator, n in (("pairwise_logit", 19), ("pairwise_tree", 20)):
            a = data.features(CFG, estimator, "A")
            b = data.features(CFG, estimator, "B")
            self.assertEqual(b[:len(a)], a)
            self.assertEqual(len(a), 17)
            self.assertEqual(len(b), n)
            self.assertIn("persistence_correlation", a)
            self.assertNotIn("predicted_correlation_change", a)
            self.assertIn("predicted_correlation_change", b)
            self.assertEqual("predicted_correlation" in b, estimator == "pairwise_tree")
            self.assertFalse(any("lsoft" in k or k.startswith("actual_") for k in b))
        with self.assertRaises(ValueError):
            data.features(CFG, "pairwise_tree", "C")

    def test_complete_sector_and_fold_boundaries(self):
        symbols = list("SUVWXY")
        stocks = self.prices[self.prices.symbol.eq("S")]
        prices = pd.concat([self.prices, *[stocks.assign(symbol=k) for k in symbols[1:]]])
        names = data.features(CFG, "pairwise_tree", "B")
        panel = pd.DataFrame(np.zeros((6, len(names))), columns=names).assign(
            fold="fold_01", stock=symbols[::-1], sector="Sector", benchmark="E",
            forecast_date=self.days[1], asof_session=self.days[0], rolling_beta=1.5,
        )
        fold = {"name": "fold_01", "test_start": self.days[1], "test_end": self.days[5]}
        with patch.object(data, "_folds", return_value=[fold]), patch.object(
            pd, "read_parquet", return_value=panel
        ) as reader:
            result = data.build_panel(CFG, prices, self.days)
            self.assertEqual(result.stock.tolist(), symbols)
            self.assertNotIn("actual_return", reader.call_args.kwargs["columns"])
            self.assertNotIn("end_date", reader.call_args.kwargs["columns"])
            reader.return_value = panel.iloc[:-1]
            with self.assertRaisesRegex(ValueError, "six stocks"):
                data.build_panel(CFG, prices, self.days)
            reader.return_value = panel
            fold["test_end"] = self.days[4]
            with self.assertRaisesRegex(ValueError, "boundary"):
                data.build_panel(CFG, prices, self.days)

    def test_calendar_keeps_cash_and_wind_down_days(self):
        dates = pd.bdate_range("2024-06-20", "2024-07-12")
        result = data.study_calendar(CFG, {"first_test": 9, "last_test": 10}, dates)
        self.assertEqual(result.trade_date.tolist(), list(dates))
        self.assertEqual(result.fold.unique().tolist(), ["fold_09", "fold_10"])
        self.assertEqual(result[result.fold.eq("fold_10")].trade_date.min(), pd.Timestamp("2024-07-01"))


if __name__ == "__main__":
    unittest.main()
