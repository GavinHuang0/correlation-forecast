"""Timing and paired comparison checks for the five-session peer study."""
import unittest

import numpy as np
import pandas as pd

from scripts import earnings_peer_analysis as analysis, earnings_peer_bias as study


class PeerBiasTests(unittest.TestCase):
    def test_average_uses_only_completed_sessions(self):
        days = pd.bdate_range("2025-06-02", periods=16)
        dates, ends = days[:10].repeat(2), days[4:14].repeat(2)
        residuals = np.arange(20, dtype=float)
        # At session 7 the outcomes ending at 5 and 6 are the last two usable panels.
        def estimate():
            return study.mature_average(dates, ends, residuals, days[[7, 8]], 2)
        np.testing.assert_allclose(estimate(), [3.5, 5.5])
        residuals[ends >= days[7]] += 1000
        np.testing.assert_allclose(estimate(), [3.5, 505.5])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            study.mature_average(dates, ends, residuals, days[[5]], 2)

    def test_missing_origins_do_not_accelerate_maturity(self):
        sessions = pd.bdate_range("2026-02-02", periods=16)
        obs = [0, 3, 5, 7]
        ends = sessions[np.array(obs) + 4]
        actual = study.mature_average(sessions[obs], ends, [2., 4., 8., 16.], sessions[[9, 10]], 2)
        np.testing.assert_allclose(actual, [3., 6.])

    def test_transformed_refits_get_their_own_residuals(self):
        self.assertEqual(study.anchor("level"), "predicted_fisher_z")
        self.assertEqual(study.anchor("fisher_rth_joint"), "fisher_rth_lasso")
        self.assertEqual(study.anchor("fisher_rth_ols_level"), "fisher_rth_ols")
        self.assertEqual(study.anchor("rth_ols_level"), "rth_ols")
        self.assertEqual(study.anchor("fisher_basket"), "fisher_lasso")

    def test_model_selection_does_not_use_current_or_post_adjusted_errors(self):
        dates = pd.date_range("2025-01-02", periods=3, freq="30D")
        p = pd.DataFrame(dict(forecast_date=dates, end_date=dates + pd.Timedelta(days=7),
                              fold=["A", "B", "C"], base=0., fixed=1., fixed_d1=0., candidate=0.,
                              candidate_d1=5., actual_correlation=0., actual_fisher_z=0.))
        forecasts, records = analysis.select_past(p, ["fixed", "candidate"])
        self.assertEqual(records[0]["selection"], "candidate")
        self.assertEqual(forecasts.selected_d1.iloc[0], 5.)
        p.loc[1:, "actual_fisher_z"] = 3.
        _, changed = analysis.select_past(p, ["fixed", "candidate"])
        self.assertEqual(changed[0], records[0])
        self.assertEqual(changed[1]["selection"], "fixed")
        p.loc[0, "end_date"] = dates[1]
        with self.assertRaisesRegex(ValueError, "immature"):
            analysis.select_past(p, ["fixed", "candidate"])

    def test_paired_scores_and_bias_direction(self):
        dates = pd.bdate_range("2024-02-01", periods=50)
        pred = pd.DataFrame({"fold": "A", "forecast_date": dates.repeat(2)})
        x = np.linspace(0.1, 1., 100)
        errors = pd.DataFrame({"ref": x, "new": -.5 * x**2})
        metrics, scores = analysis.paired(pred, errors, {"trial": [("new", "ref")]}, "z")
        self.assertLess(metrics.set_index("model").loc["new", "bias"], 0)
        self.assertAlmostEqual(scores.iloc[0].mse_gain_pct, 100*(1 - .25*(x**4).sum()/(x**2).sum()))
        self.assertEqual(scores.iloc[0].folds_won, 1)

    def test_components_sum_and_respect_sectors(self):
        frame = pd.DataFrame({"fold": "A", "forecast_date": [0, 0, 0, 0, 1, 1, 1, 1],
                              "sector": ["a", "a", "b", "b"] * 2, "actual_fisher_z": 0.})
        for model in analysis.REPORT:
            frame[model] = [0., 2., 1., 3.] * 2
        parts = pd.DataFrame(analysis.components(frame)).query("model == 'base'").set_index("component")
        self.assertAlmostEqual(parts.mse.sum(), 3.5)
        self.assertAlmostEqual(parts.loc["pooled_bias", "mse"], 2.25)
        self.assertAlmostEqual(parts.loc["within_sector", "mse"], 1.)
        self.assertAlmostEqual(parts.loc["sector_date", "mse"], .25)


if __name__ == "__main__":
    unittest.main()
