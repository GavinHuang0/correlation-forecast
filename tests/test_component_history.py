"""Component units, stock isolation, exchange-day lags and reconstruction."""
import unittest

import numpy as np
import pandas as pd

from scripts import component_history as history


def example(dates):
    panel = pd.DataFrame({"stock": "A", "sector": "S", "forecast_date": dates})
    for b in history.BENCHMARKS:
        for i, c in enumerate(history.source(b, 1)):
            panel[c] = np.arange(1., 1. + len(dates)) * (i + 1)
    return panel


class ComponentHistoryTests(unittest.TestCase):
    def test_daily_means_are_lagged_and_isolated(self):
        dates = pd.bdate_range("2023-01-03", periods=130)
        data = example(dates)
        other = data.assign(stock="B").copy()
        other[history.source("loo", 1)] *= 10
        panel = pd.concat([data, other], ignore_index=True)
        a = history.build(panel, dates)
        for sector, stock in a.groupby("stock"):
            stock = stock.reset_index(drop=True)
            for k in history.LENGTHS:
                self.assertTrue(np.isnan(stock.loc[k - 1, f"etf_cov{k}"]))
                self.assertAlmostEqual(stock.loc[k, f"etf_cov{k}"], (1 + k)/2)
                self.assertAlmostEqual(stock.loc[k, f"loo_ref{k}"], (1 + k)/2 * 3 * (10 if sector == "B" else 1))
        panel.loc[panel.forecast_date.ge(dates[126]), history.source("loo", 1)] = 100000.
        b = history.build(panel, dates)
        past = a.forecast_date.le(dates[126])
        pd.testing.assert_frame_equal(a[past], b[past])
        self.assertFalse(a[~past].equals(b[~past]))

    def test_missing_date_does_not_change_window_length(self):
        dates = pd.bdate_range("2024-01-02", periods=13)
        x = history.build(example(dates).drop(index=5), dates)
        self.assertAlmostEqual(x.loo_cov5.iloc[5], 3.)
        self.assertTrue(x.loo_cov5.iloc[6:11].isna().all())
        self.assertAlmostEqual(x.loo_cov5.iloc[11], 9.)

    def test_label_mismatch_and_nonpositive_variance_fail(self):
        data = pd.DataFrame({"cov": [-1., 1., np.nan], "var": [1., 1., np.nan], "ref": [4., 4., np.nan]})
        rho = pd.Series([-.5, .5, np.nan])
        self.assertEqual(history.compare(data, rho)["valid"], 2)
        with self.assertRaises(AssertionError):
            history.compare(data, -rho)
        data.loc[0, "ref"] = 0.
        with self.assertRaisesRegex(ValueError, "Nonpositive variance"):
            history.compare(data, rho)


if __name__ == "__main__":
    unittest.main()
