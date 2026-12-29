import unittest

import numpy as np
import pandas as pd

from scripts.continuous_spread_execution import execute as fixed_execute
from scripts.session_hedge_execution import execute


class SessionHedgeExecutionTests(unittest.TestCase):
    def setUp(self):
        # Include a four-calendar-day gap from Friday's close.
        self.days = pd.bdate_range("2025-01-17", periods=12).delete(1)
        self.calendar = pd.DataFrame({"fold": "f1", "trade_date": self.days})
        self.prices = pd.concat([
            self.calendar.drop(columns="fold").assign(symbol=s, open=100., close=100.)
            for s in ["A", "B", "ETF"]
        ], ignore_index=True)
        self.prices.loc[self.prices.symbol.eq("ETF"), "open"] = [10, 15, 11, 9, 8, 6, 6, 6, 7, 5, 5]
        self.prices.loc[self.prices.symbol.eq("ETF"), "close"] = [12, 14, 13, 10, 7, 6, 6, 6, 6, 5, 5]
        self.pairs = pd.DataFrame({
            "fold": ["f1"], "forecast_date": self.days[:1], "sector": "S", "benchmark": "ETF",
            "long": "A", "short": "B", "entry_weight": .1,
        })
        self.paths = self.path(0)

    def path(self, start):
        segment = pd.DataFrame({
            "fold": "f1", "forecast_date": self.days[start], "stock": "A", "benchmark": "ETF",
            "trade_date": self.days[start:start+5], "stock_units": .01,
            "day_etf_units": [.02, -.01, .03, .03, .04],
            "night_etf_units": [-.01, .03, 0., 0., 0.],
        })
        return pd.concat([segment, segment.assign(stock="B", day_etf_units=0., night_etf_units=0.)])

    def test_lagged_overnight_shares_open_and_close_trades_and_pnl(self):
        daily, positions = execute(
            self.pairs, self.paths.sample(frac=1, random_state=1),
            self.prices.iloc[::-1], self.days, self.calendar.iloc[::-1],
        )
        etf = positions[positions.symbol.eq("ETF")]
        np.testing.assert_allclose(etf.day_units, [.002, -.001, .003, .003, .004])
        np.testing.assert_allclose(etf.night_units, [-.001, .003, 0., 0., 0.])
        np.testing.assert_allclose(etf.trade_open, [.020, 0., 0., .027, .032])
        np.testing.assert_allclose(etf.trade_close, [-.036, .056, -.039, -.030, -.028])
        np.testing.assert_allclose(daily.etf_turnover[:5], [.056, .056, .039, .057, .060])
        np.testing.assert_allclose(daily.turnover[:5], [.256, .056, .039, .057, .260])
        np.testing.assert_allclose(daily.overnight_return[:5], [0., -.003, -.009, 0., 0.])
        np.testing.assert_allclose(daily.intraday_return[:5], [.004, .001, .006, .003, -.004])
        np.testing.assert_allclose(daily.short_dollar_days[:5], [.112*4, .1, .1, .1, 0.])
        np.testing.assert_allclose(daily.max_abs_weight[:5], [.1]*5)
        np.testing.assert_allclose(daily.gross_exposure[:5], [.22, .215, .233, .227, .232])
        self.assertTrue((daily.iloc[5:, 2:] == 0).all().all())
        curve = np.r_[0., daily.gross_return.cumsum()]
        self.assertAlmostEqual((curve - np.maximum.accumulate(curve)).min(), -.006)
        self.assertAlmostEqual(daily.gross_return.sum(), -(positions.trade_open + positions.trade_close).sum())

    def test_short_reverses_both_legs(self):
        d, p = execute(self.pairs, self.paths, self.prices, self.days, self.calendar)
        e, q = execute(self.pairs.assign(long="B", short="A"), self.paths,
                       self.prices, self.days, self.calendar)
        np.testing.assert_allclose(d.gross_return, -e.gross_return)
        np.testing.assert_allclose(d.turnover, e.turnover)
        np.testing.assert_allclose(p.trade_open, -q.trade_open)
        np.testing.assert_allclose(p.trade_close, -q.trade_close)
        np.testing.assert_allclose(e.short_dollar_days[:5], [.4, .142, .1, .1, 0.])

    def test_overlap_nets_trades_and_borrow_by_asset(self):
        pairs = pd.concat([self.pairs, self.pairs.assign(forecast_date=self.days[1], long="B", short="A")])
        paths = pd.concat([self.paths, self.path(1)])
        paths["day_etf_units"] = 0.
        paths["night_etf_units"] = np.where(paths.stock.eq("A"), -.01, 0.)
        paths.loc[paths.groupby(["forecast_date", "stock"]).cumcount().eq(4), "night_etf_units"] = 0.
        daily, pos = execute(pairs, paths, self.prices, self.days, self.calendar)
        self.assertFalse(pos.duplicated(["fold", "trade_date", "symbol"]).any())
        np.testing.assert_allclose(daily.gross_exposure[:6], [.2, 0., 0., 0., 0., .2])
        np.testing.assert_allclose(daily.etf_turnover[:6], [.012, .015, 0., 0., .007, .006])
        np.testing.assert_allclose(daily.short_dollar_days[:6], [.112*4, 0., 0., 0., .3, 0.])
        np.testing.assert_allclose(daily.overnight_return[:6], [0., -.003, 0., 0., 0., -.001])

    def test_static_paths_reproduce_v2_fixed_holding(self):
        fixed = self.paths.assign(
            day_etf_units=-.015, night_etf_units=np.where(self.paths.trade_date.eq(self.days[4]), 0., -.015),
        )
        fixed.loc[fixed.stock.eq("B"), ["day_etf_units", "night_etf_units"]] *= .5
        prices = self.prices.copy()
        prices.loc[1:4, "close"] = [101, 97, 103, 102]
        daily, _ = execute(self.pairs, fixed, prices, self.days, self.calendar)
        orders = pd.DataFrame({
            "fold":"f1", "forecast_date":self.days[0], "symbol":["A", "B", "ETF"],
            "weight":[.1, -.1, -.0075],
        })
        legacy, _ = fixed_execute(orders, prices, self.days, self.calendar)
        for key in ["gross_return", "short_dollar_days", "turnover", "gross_exposure", "max_abs_weight"]:
            np.testing.assert_allclose(daily[key], legacy[key], atol=1e-14)

    def test_idle_and_fold_boundary(self):
        cal = self.calendar.copy()
        cal.loc[5:, "fold"] = "f2"
        empty = pd.DataFrame()
        daily, pos = execute(empty, empty, empty, self.days, cal)
        self.assertTrue(pos.empty)
        self.assertTrue((daily.iloc[:, 2:] == 0).all().all())
        self.assertEqual(len(daily), len(cal))
        pairs = pd.concat([self.pairs, self.pairs.assign(fold="f2", forecast_date=self.days[6])])
        paths = pd.concat([self.paths, self.path(6).assign(fold="f2")])
        daily, _ = execute(pairs, paths, self.prices, self.days, cal)
        self.assertEqual(daily.overnight_return[6], 0.)
        self.assertEqual(daily.turnover[5], 0.)
        cal.loc[4, "fold"] = "f2"
        with self.assertRaisesRegex(ValueError, "crosses"):
            execute(pairs, paths, self.prices, self.days, cal)

    def test_malformed_inputs_fail_closed(self):
        pairs, paths, prices = self.pairs, self.paths, self.prices
        drift = paths.copy().reset_index(drop=True)
        drift.loc[2, "stock_units"] = .02
        for book, panel, marks, reason in [
            (pd.concat([pairs, pairs]), paths, prices, "duplicate"),
            (pairs.assign(entry_weight=np.nan), paths, prices, "Missing"),
            (pairs.assign(short="A"), paths, prices, "Duplicate"),
            (pairs, paths.iloc[1:], prices, "Missing"),
            (pairs, paths.assign(night_etf_units=1.), prices, "exit"),
            (pairs, drift, prices, "fixed"),
            (pairs, paths, prices.drop(0), "Missing"),
            (pairs, paths, prices.assign(open=0.), "invalid"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                execute(book, panel, marks, self.days, self.calendar)


if __name__ == "__main__":
    unittest.main()
