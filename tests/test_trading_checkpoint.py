"""Trading model recovery with only tracked files and synthetic inputs."""

import unittest

import numpy as np
import pandas as pd

from scripts import trading_checkpoint as checkpoint


class TradingCheckpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spread, cls.corr, cls.edges = checkpoint.load_checkpoint()

    def setUp(self):
        self.panel = pd.DataFrame({
            "stock": ["X", "Y"], "sector": "test", "benchmark": "ETF",
            "asof_session": pd.Timestamp("2026-08-31"),
            "forecast_date": pd.Timestamp("2026-09-01"),
        })

    def test_ensemble_with_missing_and_transformed_inputs(self):
        features = pd.DataFrame(0., index=self.panel.index, columns=checkpoint.models.CORRELATION_FEATURES)
        features["premarket_volume"] = [15000., np.nan]
        panel = self.panel.join(features)
        actual = checkpoint.models.predict_correlation(self.corr, panel)
        np.testing.assert_allclose(actual, [.06034840722027565, .05857496205248971], atol=1e-7, rtol=0.)
        with self.assertRaisesRegex(ValueError, "evaluation dates"):
            checkpoint.models.predict_correlation(
                self.corr, panel.assign(forecast_date=pd.Timestamp("2027-02-02")))

    def test_only_b_uses_new_forecasts(self):
        features = self.spread.parameters["B"]["medians"]
        rows = self.panel.assign(**features, fold=self.spread.fold["name"],
                                 end_date=pd.Timestamp("2026-09-08"))
        baseline = checkpoint.models.predict_spread(
            self.spread, rows.assign(predicted_correlation=[.6, .7]))
        revised = checkpoint.models.predict_spread(
            self.spread, rows.assign(predicted_correlation=[.7, .6]))
        a = baseline.model.eq("A")
        pd.testing.assert_frame_equal(baseline[a], revised[a])
        for column in ["day_std", "night_std"]:
            self.assertFalse(baseline.loc[~a, column].equals(revised.loc[~a, column]))
        report = pd.read_csv("experiments/spread_return/v12/replay/calibration.csv")
        pd.testing.assert_frame_equal(self.edges, report[self.edges.columns], rtol=1e-11, atol=0.)

    def test_forecasts_align_by_key_and_reject_bad_data(self):
        forecasts = self.panel.assign(predicted_correlation=[-.25, .5])
        np.testing.assert_equal(checkpoint.align_forecasts(self.panel, forecasts.iloc[::-1]), [-.25, .5])
        for bad in (forecasts.iloc[:1], forecasts.iloc[[0, 0]], forecasts.assign(stock=["X", "Z"]),
                    forecasts.assign(asof_session=pd.Timestamp("2026-08-28")),
                    forecasts.assign(predicted_correlation=np.nan), forecasts.assign(predicted_correlation=1.1),
                    forecasts.assign(actual_return=1)):
            with self.assertRaises(ValueError):
                checkpoint.align_forecasts(self.panel, bad)


if __name__ == "__main__":
    unittest.main()
