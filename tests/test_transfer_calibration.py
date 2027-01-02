"""Independent timing, alignment, and residual-fit checks for the transfer study."""
import unittest

import numpy as np
import pandas as pd

from scripts import transfer_calibration as study


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2025-01-02", periods=25)
        pos = np.array([0, 1, 2, 3, 9, 10, 11, 19, 20])
        self.x = pd.DataFrame({"constant": 1., "event": [0., 1., 0., 1., 0., 1., 0., 1., 0.]})
        self.df = pd.DataFrame({
            "target": "t2_etf", "fold": list("AAAABBBCC"), "sector": "S", "stock": "A",
            "forecast_date": dates[pos], "end_date": dates[pos + 4],
            "actual_fisher_z": np.arange(len(pos), dtype=float) / 10,
            "actual_correlation": np.tanh(np.arange(len(pos), dtype=float) / 10),
            "active": 0.1,
        })
        self.forecasts = pd.DataFrame({"a": self.df.actual_fisher_z - self.x.event - 0.2,
                                       "b": np.sin(self.df.actual_fisher_z)})
        self.variants = {"both": ["constant", "event"], "one": ["constant"]}

    def fit(self, names=None):
        return study._fit(self.df, self.x, self.forecasts if names is None else self.forecasts[names],
                          self.variants, folds=["B", "C"])

    def test_expanding_fit_and_separate_models(self):
        result = self.fit()
        np.testing.assert_allclose(result.a_both, self.df.actual_fisher_z.iloc[4:])
        np.testing.assert_allclose(result.b_both, self.fit(["b"]).b_both)
        np.testing.assert_allclose(result.a_one.iloc[:3], result.a.iloc[:3] + 0.7, atol=1e-14)
        np.testing.assert_allclose(result.a_one.iloc[3:], result.a.iloc[3:] + 0.2 + 3 / 7, atol=1e-14)

    def test_current_labels_never_enter_current_fit(self):
        before = self.fit()
        self.df.loc[self.df.fold.eq("B"), "actual_fisher_z"] += 5.
        changed = self.fit()
        pd.testing.assert_frame_equal(changed.iloc[:3], before.iloc[:3])
        self.assertTrue((changed.b_one.iloc[3:] > before.b_one.iloc[3:]).all())

    def test_fold_maturity_strictly_before_origin(self):
        self.df.loc[3, "end_date"] = self.df.loc[4, "forecast_date"]
        with self.assertRaisesRegex(ValueError, "immature"):
            self.fit()

    def test_duplicate_missing_or_displaced_rows_fail(self):
        df = self.df.assign(a=self.forecasts.a).sample(frac=1., random_state=17)
        np.testing.assert_allclose(study._align(self.df, df, ["a"]).a, self.forecasts.a)
        for wrong in (df.iloc[1:], pd.concat([df.iloc[1:], df.iloc[1:2]]), df.assign(stock="Z"),
                      df.assign(target="t2_loo"), df.assign(a=np.inf)):
            with self.assertRaises(ValueError):
                study._align(self.df, wrong, ["a"])
        with self.assertRaises(AssertionError):
            study._align(self.df, df.assign(actual_correlation=0.), ["a"])
        with self.assertRaises(AssertionError):
            study._align(self.df, df.assign(active=0.), ["active"])


if __name__ == "__main__":
    unittest.main()
