"""Synthetic checks for the T2 ETF news review. No market files needed."""

import unittest

import numpy as np
import pandas as pd

from scripts import forecast_c6_audit as audit


class C6AuditTest(unittest.TestCase):
    def test_no_llm_features_precede_current_date_and_include_empty_days(self):
        dates = pd.date_range("2023-01-01", periods=65)
        scope = pd.DataFrame({"forecast_date": dates, "stock": "A", "sector": "X"})
        ledger = scope.iloc[:64].copy()
        ledger["role"] = ["P"] * 63 + ["I"]
        ledger["aggregation_weight"] = 1
        common = ledger.tail(1).assign(role="C", aggregation_weight=3)
        roles = audit.role_features(scope, pd.concat([ledger, common]))
        self.assertTrue(roles.dP[:63].isna().all())
        self.assertAlmostEqual(roles.at[63, "contrast"], 0.5)
        self.assertAlmostEqual(roles.at[63, "dcontrast"], 1.5)
        self.assertAlmostEqual(roles.at[63, "dtarget_peer"], 1.25)
        self.assertEqual(roles.loc[64, audit.ROLES].sum(), 0.0)

    def test_donor_rotates_sectors_within_each_date(self):
        sample = pd.DataFrame({"sector": list("ABAB"), "forecast_date": [1, 1, 2, 2]})
        for col in audit.C6:
            sample[col] = [1, 2, 3, 4]
        rotated = audit.wrong_sector(sample)
        self.assertEqual(rotated[audit.C6[0]].tolist(), [2, 1, 4, 3])
        with self.assertRaises(ValueError):
            audit.wrong_sector(sample.iloc[:-1])

    def test_mature_bias_excludes_todays_close_and_future_errors(self):
        frame = pd.DataFrame({
            "forecast_date": [1, 2, 3, 4, 5, 6],
            audit.END: [3, 3, 4, 5, 6, 7],
            "_residual_fisher_z": [1, 3, 4, 6, 100, 200],
        })
        mean = audit.mature_bias(frame, window=2)
        np.testing.assert_allclose(mean, [np.nan] * 4 + [3, 5], equal_nan=True)

    def test_omissions_pool_squared_errors_across_remaining_folds(self):
        frame = pd.DataFrame({
            "fold": ["a", "b", "c"], "actual_fisher_z": 0.0, "c6": [1, 2, 3],
        })
        for name in ("base", "quality", "stale20", "permuted", "intercept", "contrasts", "wrong_sector"):
            frame[name] = [3, 2, 2]
        gains = audit.omission_sensitivity(frame, "test")
        np.testing.assert_allclose(gains.base, [1 - 13/8, 1 - 10/13, 1 - 5/13])

    def test_boundary_label_overlap_rejected(self):
        frame = pd.DataFrame({
            "forecast_date": [1, 7, 13, 19], audit.END: [5, 11, 17, 23],
            "target": audit.TARGET, "fold": ["fold_06", "fold_07", "fold_08", "fold_09"],
        })
        audit.checked_split(frame, "fold_09")
        frame.loc[2, audit.END] = 19
        with self.assertRaisesRegex(ValueError, "outcome crosses"):
            audit.checked_split(frame, "fold_09")

    def test_mse_breakdown_sums_to_total_and_sector_shift_cannot_change_stock_error(self):
        frame = pd.DataFrame({
            "fold": ["f1"] * 4 + ["f2"] * 4,
            "forecast_date": [1] * 4 + [2] * 2 + [3] * 2,
            "sector": list("AABBAABB"),
            "actual_fisher_z": np.arange(8), "base": 0.0,
            "shift": [1, 1, 2, 2, 3, 3, 4, 4],
        })
        base = audit.components(frame, "base")
        shifted = audit.components(frame, "shift")
        self.assertAlmostEqual(sum(base.values()), (frame.actual_fisher_z**2).mean())
        self.assertAlmostEqual(sum(shifted.values()), ((frame.actual_fisher_z - frame["shift"])**2).mean())
        self.assertAlmostEqual(base["stock_within_sector"], shifted["stock_within_sector"])


if __name__ == "__main__":
    unittest.main()
