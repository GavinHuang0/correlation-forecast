import unittest

import numpy as np
import pandas as pd

from scripts.continuous_spread_experiment import charge_costs
from scripts.sector_selection_random import simulate
from scripts.session_hedge_execution import execute


CFG = {"screen": {"cost_bps_per_side": 2, "borrow_rate": .01}}


class RandomControlTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2025-01-17", periods=15).delete(1)
        self.calendar = pd.DataFrame({
            "fold": ["f"] * 8 + ["g"] * 6, "trade_date": self.dates,
        })
        self.prices = pd.concat([
            pd.DataFrame({"trade_date": self.dates, "symbol": s,
                          "open": 50. + 10 * i + np.arange(14),
                          "close": 52. + 10 * i + np.arange(14) * (1 + .1 * i)})
            for i, s in enumerate(["A", "B", "C", "D", "ETF"])
        ], ignore_index=True)
        # Both sectors share an ETF. These opening trades must net by symbol.
        self.pairs = pd.DataFrame({
            "fold": ["f", "f", "f", "g"], "forecast_date": self.dates[[1, 0, 0, 8]],
            "sector": ["s", "t", "s", "s"], "benchmark": "ETF",
            "long": ["B", "C", "A", "A"], "short": ["A", "D", "B", "B"],
            "hedge": [.5, .5, -.5, -.5],
        }, index=[5, 1, 9, 8])
        self.weights = np.array([[.05, .10, .10, .02], [.01, 0., 0., .10], [0.] * 4])

    def run_sim(self, weights=None, pairs=None, prices=None):
        return simulate(
            self.pairs if pairs is None else pairs, self.weights if weights is None else weights,
            self.prices if prices is None else prices, self.dates, self.calendar.iloc[::-1], CFG,
        )

    def test_matches_v3_net_positions_for_every_path(self):
        beta = {"A": 1., "B": .5, "C": .5, "D": 1.}
        quotes = self.prices.set_index(["trade_date", "symbol"]).open
        paths = []
        for row in self.pairs.itertuples():
            start = self.dates.get_loc(row.forecast_date)
            for stock in [row.long, row.short]:
                etf = -beta[stock] / quotes[row.forecast_date, row.benchmark]
                paths.append(pd.DataFrame({
                    "fold": row.fold, "forecast_date": row.forecast_date, "stock": stock,
                    "benchmark": row.benchmark, "trade_date": self.dates[start:start+5],
                    "stock_units": 1 / quotes[row.forecast_date, stock],
                    "day_etf_units": etf, "night_etf_units": [etf] * 4 + [0.],
                }))
        result = self.run_sim()
        for index, weights in enumerate(self.weights):
            daily, _ = execute(self.pairs.assign(entry_weight=weights), pd.concat(paths),
                               self.prices, self.dates, self.calendar)
            expected = charge_costs(daily, 2., .01)
            self.assertEqual(set(result), set(expected) - {"fold", "trade_date"})
            for field, values in result.items():
                with self.subTest(path=index, field=field):
                    np.testing.assert_allclose(values[index], expected[field], rtol=0., atol=1e-14)
        self.assertAlmostEqual(result["etf_turnover"][0, 0], 0.)
        self.assertAlmostEqual(result["overnight_return"][0, 8], 0.)
        self.assertAlmostEqual(result["short_dollar_days"][0, 0], (.1*62/60 + .1*82/80)*4)

    def test_partial_price_history_and_empty_calendar_positions(self):
        inactive = self.prices.symbol.eq("C") & self.prices.trade_date.ge(self.dates[5])
        sparse = self.run_sim(prices=self.prices[~inactive])
        for field, values in self.run_sim().items():
            np.testing.assert_array_equal(values, sparse[field])
        empty = self.run_sim(weights=np.zeros((3, 0)), pairs=self.pairs.iloc[:0])
        for values in empty.values():
            self.assertEqual(values.shape, (3, len(self.calendar)))
            self.assertFalse(values.any())

    def test_invalid_input_rejected(self):
        for invalid in (np.ones((1, 3)), -self.weights, self.weights * np.nan, np.ones(4)):
            with self.assertRaisesRegex(ValueError, "weights"):
                self.run_sim(weights=invalid)
        with self.assertRaisesRegex(ValueError, "price"):
            self.run_sim(prices=self.prices.drop(0))
        crosses = self.pairs.copy()
        crosses.loc[5, "forecast_date"] = self.dates[4]
        with self.assertRaisesRegex(ValueError, "fold"):
            self.run_sim(pairs=crosses)


if __name__ == "__main__":
    unittest.main()
