"""Synthetic checks for pre-open risk features and historical endpoint alignment."""

import unittest

import numpy as np
import pandas as pd

from scripts.sector_risk_features import build


class RiskFeatureTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2024-01-02", periods=14).delete(4)
        self.settings = dict(vol_days=4, pair_windows=4, min_vol=2, min_pair=2)
        self.pairs = pd.DataFrame({
            "forecast_date": self.days[10], "long": "L", "short": "S", "benchmark": "E",
            "hedge": [-.5, 1.], "gross_factor": [2.5, 3.],
        }, index=[24, 7])
        self.prices = pd.DataFrame({
            "trade_date": np.tile(self.days, 3), "symbol": np.repeat(list("LSE"), len(self.days)),
            "open": 100., "close": 100.,
        })
        for name, opens, closes in [
            ("L", [90, 110, 80, 95], [100, 100, 78, 92]),
            ("S", [110, 90, 90, 100], [100, 105, 105, 95]),
            ("E", [100, 100, 125, 80], [98, 99, 112, 84]),
        ]:
            same = self.prices.symbol.eq(name)
            self.prices.loc[same & self.prices.trade_date.isin(self.days[2:6]), "open"] = opens
            self.prices.loc[same & self.prices.trade_date.isin(self.days[6:10]), "close"] = closes

    def test_trailing_returns_fixed_signed_hedge_and_downside_denominator(self):
        risk = build(self.pairs, self.prices, self.days, self.settings)
        pd.testing.assert_frame_equal(self.pairs, risk[self.pairs.columns])
        daily = [98/100 - 1, 99/98 - 1, 112/99 - 1, 84/112 - 1]
        spread = np.array([100/90 - 100/110, 100/110 - 105/90, 78/80 - 105/90, 92/95 - 95/100])
        etf = np.array([98/100, 99/100, 112/125, 84/80]) - 1
        for row in risk.itertuples():
            values = (spread + row.hedge * etf) / row.gross_factor
            self.assertAlmostEqual(row.sector_vol, np.std(daily, ddof=1))
            self.assertAlmostEqual(row.hedge_burden, 1 + abs(row.hedge)/2)
            self.assertAlmostEqual(row.pair_vol, values.std(ddof=1))
            self.assertAlmostEqual(row.downside, np.sqrt(np.minimum(values, 0).dot(
                np.minimum(values, 0)) / 4))
            self.assertEqual((row.vol_obs, row.pair_obs), (4, 4))

    def test_no_entry_or_future_marks_and_no_early_wraparound(self):
        pairs = pd.concat([self.pairs, self.pairs.assign(forecast_date=self.days[1])])
        baseline = build(pairs, self.prices, self.days, self.settings)
        past = self.prices[self.prices.trade_date.lt(self.days[10])]
        pd.testing.assert_frame_equal(baseline, build(pairs, past, self.days, self.settings))
        future = self.prices.copy()
        future.loc[future.trade_date.ge(self.days[10]), "close"] *= 3
        pd.testing.assert_frame_equal(baseline, build(pairs, future, self.days, self.settings))
        self.assertTrue(baseline.iloc[2:][["vol_obs", "pair_obs"]].eq(0).all().all())
        self.assertTrue(baseline.iloc[2:][["sector_vol", "downside", "pair_vol"]].isna().all().all())

    def test_missing_endpoints_do_not_extend_the_windows(self):
        prices = self.prices.copy()
        prices.loc[prices.symbol.eq("E") & prices.trade_date.eq(self.days[8]), "close"] = np.nan
        prices.loc[prices.symbol.eq("L") & prices.trade_date.eq(self.days[3]), "open"] = 0.
        risk = build(self.pairs, prices, self.days, self.settings)
        row = risk.iloc[0]
        self.assertEqual((row.vol_obs, row.pair_obs), (2, 2))
        self.assertAlmostEqual(row.sector_vol, np.std([98/100 - 1, 99/98 - 1], ddof=1))
        valid = [(100/90 - 100/110 - .5*(98/100 - 1))/2.5, (92/95 - 95/100 - .5*(84/80 - 1))/2.5]
        self.assertAlmostEqual(row.pair_vol, np.std(valid, ddof=1))
        strict = build(self.pairs, prices, self.days, dict(self.settings, min_vol=3, min_pair=3))
        self.assertTrue(strict[["sector_vol", "downside", "pair_vol"]].isna().all().all())

    def test_bad_calendar_or_inconsistent_hedge(self):
        with self.assertRaises(ValueError):
            build(self.pairs, self.prices, self.days.delete(10), self.settings)
        with self.assertRaises(ValueError):
            build(self.pairs.assign(gross_factor=1.), self.prices, self.days, self.settings)


if __name__ == "__main__":
    unittest.main()
