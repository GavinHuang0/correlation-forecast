"""Timing and missing-pair invariants of the 08:30 ET response."""
import unittest

import numpy as np
import pandas as pd

from scripts import jump_response as jump


class TestResponse(unittest.TestCase):
    def test_cutoff_and_eastern_dst(self):
        dates = pd.to_datetime(["2024-01-08", "2024-07-08"])
        bars = pd.DataFrame(dict(
            trade_date=dates.repeat(4), symbol="SPY",
            timestamp_utc=pd.date_range("2024-01-08 13:00", periods=4, freq="15min", tz="UTC")
            .append(pd.date_range("2024-07-08 12:00", periods=4, freq="15min", tz="UTC")),
            bar_start_et=["08:00:00", "08:15:00", "08:30:00", "08:45:00"]*2,
            close=[1., 2., 3., 250., 4., 5., 6., 500.]))
        pts = jump.marks(bars, dates, ["SPY"])
        self.assertEqual(list(pts), ["0815", "0830", "0845"])
        np.testing.assert_array_equal(pts["0815"].SPY, [1., 4.])
        np.testing.assert_array_equal(pts["0830"].SPY, [2., 5.])
        np.testing.assert_array_equal(pts["0845"].SPY, [3., 6.])
        bars.loc[6, "bar_start_et"] = "08:45:00"
        with self.assertRaisesRegex(ValueError, "timestamps"):
            jump.marks(bars, dates, ["SPY"])

    def test_pairing_zero_moves_and_direction(self):
        dates = pd.to_datetime(["2024-01-08"])
        a = pd.DataFrame(1., index=dates, columns=["A", "B", "C", "D", "SPY", "ETF"])
        b = a.copy()
        b.loc[:, "D"] = np.nan
        b.loc[:, "SPY"] = np.exp(.01)
        c = pd.DataFrame([[np.exp(-.02), np.exp(-.01), 1., 2., np.exp(-.02), np.nan]],
                         columns=a.columns, index=dates)
        scales = pd.DataFrame(.01, index=dates, columns=list("ABCD"))
        spy = pd.DataFrame(dict(close=np.exp(-.03), scale=.01), index=dates)
        row = jump.response({"0815":a, "0830":b, "0845":c}, scales, spy, ["ETF"]).iloc[0]
        self.assertEqual(row.pre_n, 3)
        self.assertEqual(row.resp_n, 3)
        self.assertAlmostEqual(row.pre_abs_spy, 1.)
        self.assertAlmostEqual(row.resp_down, 3.)
        self.assertAlmostEqual(row.resp_minus_pre, 2.)
        self.assertAlmostEqual(row.spy_overnight, 4.)
        self.assertAlmostEqual(row.resp_breadth, 2/3)
        self.assertAlmostEqual(row.resp_align, 2/3)
        self.assertAlmostEqual(row.resp_size, 1.)
        self.assertEqual(row.resp_sector_n, 0)
        self.assertTrue(pd.isna(row.resp_sectors))

    def test_no_pair_preserves_missingness(self):
        left = pd.DataFrame({"A":[np.nan], "SPY":[1.], "ETF":[1.]})
        right = pd.DataFrame({"A":[2.], "SPY":[np.nan], "ETF":[1.]})
        row = jump.interval(left, right, pd.DataFrame({"A":[.01]}), pd.Series([.02]), ["ETF"]).iloc[0]
        self.assertEqual(row.n, 0)
        self.assertTrue(row[["spy", "abs_spy", "breadth", "size", "align", "dispersion"]].isna().all())

    def test_regular_history_lag(self):
        dates = pd.bdate_range("2024-02-12", periods=24)
        records = [(d.strftime("%Y-%m-%d"), "09:30", "09:45") for d in dates]
        moves = np.arange(1, 25)/1000.
        bars = pd.DataFrame(dict(
            trade_date=dates, symbol="SPY", open=1., close=np.exp(moves), bar_start_et="09:30:00",
            timestamp_utc=(dates+pd.Timedelta("09:30:00")).tz_localize("America/New_York").tz_convert("UTC")))
        lag = jump.prior_spy(bars, records, dates[21:])
        np.testing.assert_allclose(lag.scale, [np.sqrt(np.mean(moves[k:k+21]**2)) for k in range(3)])
        np.testing.assert_array_equal(lag.close, np.exp(moves[20:-1]))
        np.testing.assert_array_equal(lag["asof"], dates[20:-1])
        bars.loc[23, "close"] = 999.
        pd.testing.assert_frame_equal(jump.prior_spy(bars, records, dates[21:]), lag)
        with self.assertRaisesRegex(ValueError, "Missing regular bar"):
            jump.prior_spy(bars.drop(index=22), records, dates[21:])
