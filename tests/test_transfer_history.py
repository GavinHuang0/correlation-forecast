"""Tests for the clock, close-to-open construction and dense rolling history."""
import unittest

import numpy as np
import pandas as pd

from scripts import transfer_history as history


class HistoryTests(unittest.TestCase):
    def test_exact_boundaries_and_early_close(self):
        bounds = history.session_bounds([("2025-07-03", "09:30", "13:00"),
                                          ("2025-07-07", "09:30", "16:00"),
                                          ("2025-07-08", "09:30", "16:00"),
                                          ("2025-07-09", "09:30", "16:00")])
        days = bounds.index
        rows = [(days[0], "12:45:00", 9., 10.),
                (days[1], "09:30:00", 12., 13.),
                (days[1], "15:30:00", 14., 15.),  # missing scheduled last bar
                (days[2], "09:30:00", 20., 22.),
                (days[2], "15:45:00", 23., 24.),
                (days[3], "09:45:00", 25., 26.)]  # missing scheduled opening bar
        bars = pd.DataFrame(rows, columns=["trade_date", "bar_start_et", "open", "close"])
        np.testing.assert_allclose(history.overnight(bars, bounds),
                                   [np.nan, np.log(12./10.), np.nan, np.nan], equal_nan=True)

    def test_missing_session_does_not_compress_window(self):
        cov = pd.Series([1., 2., np.nan, -1., 4., 5.])
        x = pd.Series(4., index=cov.index)
        y = pd.Series(9., index=cov.index)
        z = history.lagged_correlations(cov, x, y, [2])[2]
        np.testing.assert_allclose(z, [np.nan, np.nan, .25, np.nan, np.nan, .25], equal_nan=True)

    def test_stock_exclusion_full_history_and_future_features(self):
        sector = history.price.Sector(name="S", benchmark="ETF", stocks=tuple("ABCDEF"))
        sessions = pd.bdate_range("2024-02-01", periods=135, name="forecast_date")
        keys = pd.MultiIndex.from_product([sessions, sector.stocks], names=["forecast_date", "stock"])
        x = keys.to_frame(index=False)
        x["sector"] = sector.name
        for b in history.BENCHMARKS:
            for field, value in zip(history.target.COMPONENTS, [1., 2., 8.]):
                x[f"target_{b}_t1_{field}"] = value
        rng = np.random.default_rng(397)
        gaps = pd.DataFrame(rng.normal(.001, .03, (len(sessions), 7)),
                            index=sessions, columns=[*sector.stocks, sector.benchmark])
        trial = history.sector_history(x, sector, gaps)
        first = trial.loc[trial.stock.eq("A")].reset_index(drop=True)
        self.assertAlmostEqual(first.etf_r126.iloc[126], .25)
        peer = np.log1p(np.expm1(gaps[list("BCDEF")]).mean(axis=1))
        self.assertAlmostEqual(first.loo_benchmark_gap.iloc[126], peer.iloc[125])
        a, b = gaps.A.iloc[:126], peer.iloc[:126]
        self.assertAlmostEqual(first.loo_o126.iloc[126], a.dot(b) / np.sqrt(a.dot(a) * b.dot(b)))
        self.assertAlmostEqual(first.etf_benchmark_gap.iloc[126], gaps.ETF.iloc[125])
        expected = history.KEYS + [col for b in history.BENCHMARKS
                                   for col in history.rth_names(b) + history.overnight_names(b)]
        self.assertEqual(list(trial), expected)
        gaps.iloc[126:] *= -1
        x.loc[x.forecast_date.ge(sessions[126]), "target_etf_t1_realized_covariance"] = -1.
        after = history.sector_history(x, sector, gaps)
        past = trial.forecast_date.le(sessions[126])
        pd.testing.assert_frame_equal(trial[past], after[past])
        self.assertFalse(after[~past].equals(trial[~past]))

    def test_invalid_calendar_order(self):
        with self.assertRaisesRegex(ValueError, "unique and ordered"):
            history.session_bounds([("2024-01-04", "09:30", "16:00"), ("2024-01-03", "09:30", "16:00")])


if __name__ == "__main__":
    unittest.main()
