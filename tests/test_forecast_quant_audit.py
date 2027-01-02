"""Chronology, transformations and resampling of the quantitative review."""

import unittest

import numpy as np
import pandas as pd

from scripts import forecast_quant_audit as audit


class ForecastQuantAuditTests(unittest.TestCase):
    def test_peer_mean_excludes_target_and_lag_precedes_purging(self):
        dates = pd.bdate_range("2023-01-02", periods=21)
        frame = pd.DataFrame({
            "forecast_date": dates.repeat(3), "sector": "s", "stock": ["a", "b", "c"] * 21,
            "stock_overnight_return": [0.04, 0.01, -0.01] + [0.02] * 60,
            "sector_overnight_return": 0.0, "relative_premarket_volume_20d": 1.0,
            "scheduled_preopen_macro_count": 0, "fomc_decision_day": 0,
        })
        features = audit.make_features(frame.iloc[::-1])
        self.assertAlmostEqual(features.peer_gap.iloc[0], np.log1p(4))
        self.assertTrue(features.lag20_peer_gap.iloc[:60].isna().all())
        self.assertAlmostEqual(features.lag20_peer_gap.iloc[60], np.log1p(4))
        self.assertAlmostEqual(features.peer_gap.iloc[60], 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit.make_features(pd.concat([frame, frame.iloc[:1]]))

    def test_overlapping_or_future_labels_cannot_change_any_correction(self):
        x = pd.DataFrame({
            "fold": ["prior", "prior", "prior", "test", "test"],
            "stock": ["a", "b", "b", "a", "b"], "sector": "s",
            "forecast_date": pd.to_datetime([
                "2023-10-02", "2023-11-02", "2023-12-29", "2024-01-02", "2024-01-03",
            ]),
            "end_date": pd.to_datetime([
                "2023-10-06", "2023-11-08", "2024-01-02", "2024-01-08", "2024-01-09",
            ]),
            "predicted_fisher_z": [0.2, 0.4, 0.5, 0.1, 0.5],
            "error": [-0.1, -0.2, 0.6, 0.5, 0.4],
            "actual_correlation": [0.1, 0.2, 0.6, 0.7, 0.8],
        })
        for name in audit.SIGNALS:
            x[name] = [0, 2, 2, 0, 2]
            x["lag20_" + name] = x[name]
        first = audit.prequential(x)
        x.loc[2:, ["error", "actual_correlation"]] = -0.9
        second = audit.prequential(x)
        self.assertTrue((first.train_rows == 2).all())
        self.assertTrue((first.train_last_target_end < first.forecast_date).all())
        self.assertAlmostEqual(first.gap_only.iloc[0], 0.1)
        self.assertAlmostEqual(first.gap_only.iloc[1], 0.3)
        np.testing.assert_allclose(first.stock_bias, [0, 0.3])
        np.testing.assert_allclose(first.stock_centered, [0.15, 0.45])
        np.testing.assert_allclose(first.stock_within_sector, first.stock_centered)
        columns = first.columns.difference(x.columns)
        pd.testing.assert_frame_equal(first[columns], second[columns])

    def test_raw_taylor_uses_signed_curvature_and_prior_mse(self):
        train = pd.DataFrame({
            "predicted_fisher_z": [0.0, 0.0], "actual_correlation": [-0.1, 0.1],
            "error": [-0.2, 0.2],
        })
        rho = np.array([-0.5, 0.0, 0.5])
        test = pd.DataFrame({"predicted_fisher_z": np.arctanh(rho)})
        taylor, offset = audit.raw_forecasts(train, test)
        np.testing.assert_allclose(taylor, [-0.485, 0, 0.485])
        np.testing.assert_allclose(offset, rho)

    def test_blocks_pair_models_and_preserve_fold_sizes(self):
        index = pd.MultiIndex.from_product([["a", "b"], range(5)], names=["fold", "day"])
        frame = pd.DataFrame({
            "one": [1] * 5 + [100] * 5,
            "two": np.arange(10), "three": 2 * np.arange(10),
        }, index=index)
        totals = audit.block_totals(frame, block=3, draws=50)
        self.assertTrue((totals[:, 0] == 505).all())
        self.assertTrue((totals[:, 2] == totals[:, 1] * 2).all())
        self.assertGreater(totals[:, 1].std(), 0)

    def test_group_contributions_and_leave_one_out(self):
        frame = pd.DataFrame({
            "forecast_date": pd.to_datetime(["2024-01-02"] * 2),
            "sector": ["alpha", "beta"], "stock": ["a", "b"],
            "actual_fisher_z": [0.0, 0.0], "predicted_fisher_z": [1.0, 2.0],
            "stock_centered": [0.0, 2.0],
        })
        groups = pd.DataFrame(audit.concentration(frame, "test", "stock_centered"))
        stocks = groups.loc[groups.group.eq("stock")]
        self.assertAlmostEqual(stocks.contribution_to_pooled_gain_pp.sum(), 20)
        self.assertEqual(stocks.gain_excluding_group_pct.tolist(), [0.0, 100.0])
        self.assertEqual(stocks.rank_changes.sum(), 0)


if __name__ == "__main__":
    unittest.main()
