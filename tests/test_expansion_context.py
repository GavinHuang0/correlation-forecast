"""Coverage, cutoffs and lagging for experiment 1B.1 stock context."""
import unittest

import numpy as np
import pandas as pd

from scripts import expansion_context as ctx


def bar(day, at, session, start, end):
    stamp = pd.Timestamp(f"{day.date()} {at}", tz="America/New_York").tz_convert("UTC")
    return dict(symbol="EXAMPLE", timestamp_utc=stamp, trade_date=day, bar_start_et=at,
                session=session, open=start, close=end, volume=25)


class ExpansionContextTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.DatetimeIndex(["2023-11-22", "2023-11-24", "2023-11-27"])
        self.closes = pd.Series(pd.to_timedelta(["16:00:00", "13:00:00", "16:00:00"]), index=self.days)
        self.rth = pd.DataFrame([bar(d, "09:30:00", "regular", 80., 100.) for d in self.days])
        self.grid = {d: frozenset(["09:30:00"]) for d in self.days}
        self.ext = pd.DataFrame([
            bar(self.days[0],"16:00:00","aftermarket",100.,97.),
            bar(self.days[1],"08:45:00","premarket",101.,111.),
            bar(self.days[1],"13:00:00","aftermarket",100.,105.),
            bar(self.days[2],"04:00:00","premarket",98.,99.),
        ])

    def test_clock_boundaries(self):
        ctx.validate_extended(self.ext,self.closes)
        for minute,window in (("09:00:00","premarket"), ("04:01:00","premarket"),
                              ("12:45:00","aftermarket"), ("20:00:00","aftermarket")):
            sample = pd.DataFrame([bar(self.days[1],minute,window,100.,100.)])
            with self.assertRaises(ValueError):
                ctx.validate_extended(sample,self.closes)

    def test_calendar_shift_and_missing_session(self):
        data = ctx.stock_context(self.rth,self.ext,self.days,self.grid)
        self.assertTrue(np.isnan(data.stock_overnight_return.iat[0]))
        self.assertAlmostEqual(data.stock_overnight_return.iat[1],.11)
        self.assertAlmostEqual(data.prior_aftermarket_return.iat[1],-.03)
        self.assertAlmostEqual(data.prior_aftermarket_return.iat[2],.05)
        self.assertAlmostEqual(data.lagged_realized_volatility.iat[1],np.log(100./80.))
        sparse = ctx.stock_context(self.rth.drop(index=1),self.ext.drop(index=2),self.days,self.grid)
        self.assertTrue(np.isnan(sparse.stock_overnight_return.iat[2]))
        self.assertTrue(np.isnan(sparse.lagged_realized_volatility.iat[2]))
        self.assertEqual(sparse.stock_prior_aftermarket_available.iat[2],0)
        self.assertEqual(sparse.stock_premarket_available.iat[2],1)

    def test_current_regular_and_aftermarket_bars_cannot_change_own_forecast(self):
        before = ctx.stock_context(self.rth,self.ext,self.days,self.grid)
        self.rth.loc[1,"close"] = 150.
        self.ext.loc[2,"close"] = 151.
        after = ctx.stock_context(self.rth,self.ext,self.days,self.grid)
        pd.testing.assert_frame_equal(before.iloc[:2],after.iloc[:2])
        self.assertNotEqual(before.stock_overnight_return.iat[2],after.stock_overnight_return.iat[2])

    def test_existing_sector_state_must_be_identical(self):
        rows = pd.DataFrame(dict(sector="T", forecast_date=self.days[0], stock=list("ABCDEF"),
                                 **{c:1. for c in ctx.SHARED}))
        shared = ctx.fixed_context(rows)
        stock = ctx.stock_context(self.rth,self.ext,self.days,self.grid)
        result = ctx.join_context(shared,stock,"T","EXAMPLE")
        self.assertEqual(result.columns.tolist(),ctx.KEYS+ctx.FEATURES)
        self.assertEqual(result.shape,(1,37))
        rows.loc[3,"lagged_sector_return_dispersion"] = 2.
        with self.assertRaises(ValueError):
            ctx.fixed_context(rows)

    def test_opening_reversal_requires_both_close_comparisons(self):
        data = self.rth.copy()
        data["open"] = [100., 80., 115.]
        data["close"] = [100., 79., 101.]
        flags = ctx.opening_reversals(data, self.days)
        self.assertEqual(list(flags.date), [self.days[2]])
        self.assertAlmostEqual(flags.vs_prior.iat[0], 115./79.-1.)
        self.assertAlmostEqual(flags.vs_first_close.iat[0], 115./101.-1.)
        self.assertTrue(ctx.opening_reversals(data.drop(index=1),self.days).empty)


if __name__ == "__main__":
    unittest.main()
