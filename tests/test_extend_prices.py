"""Timing, price-scale and completeness checks for the 2013–2015 research archive."""
import unittest

import numpy as np
import pandas as pd

from scripts.extend_prices_fetch import aggregate
from scripts.extend_prices import align, factors, JOIN, LAST, schedule, CALENDAR


class ExtendedPrices(unittest.TestCase):
    def test_schedule(self):
        if not CALENDAR.exists():
            self.skipTest("No historical core calendar")
        sizes,bins=schedule()
        self.assertEqual(len(sizes.loc[:LAST]),756)
        self.assertEqual(sizes.loc["2014-07-03"],14)
        self.assertFalse(pd.Timestamp("2014-07-03 13:00") in bins)
        self.assertEqual(sizes.loc[JOIN],26)
        self.assertTrue(bins.is_unique)

    def test_aggregate_no_fill(self):
        bars=pd.DataFrame(dict(timestamp=pd.to_datetime(["2014-04-01 13:29","2014-04-01 13:30",
                       "2014-04-01 13:44","2014-04-01 14:00","2014-04-01 20:00"],utc=True),
                       ticker="EX",open=[10,11,12,13,14],close=[11,12,13,14,15],volume=[1,2,3,4,5]))
        d=aggregate(bars)
        self.assertEqual(d.bin.dt.strftime("%H:%M").tolist(),["09:30","10:00"])
        self.assertEqual(d.open.tolist(),[11,13])
        self.assertEqual(d.close.tolist(),[13,14])
        self.assertEqual(d.volume.tolist(),[5,4])
        with self.assertRaises(ValueError):
            aggregate(pd.concat([bars,bars]))

    @staticmethod
    def example():
        dates=pd.DatetimeIndex(["2015-12-29","2015-12-30",LAST,JOIN])
        def event(d):
            return int(d.tz_localize("America/New_York").timestamp())
        obj=dict(symbol="EX",rows=[dict(date=d.strftime("%Y-%m-%d"),close=100.,adjclose=a)
                for d,a in zip(dates,[90.,90.,90.,100.])],
                events=dict(splits={"s":dict(date=event(LAST),numerator=2,denominator=1)},
                        dividends={"d":dict(date=event(JOIN),amount=10)}))
        return dates,obj

    def test_scale(self):
        dates,obj=self.example()
        a=factors(obj,dates)
        np.testing.assert_allclose(a.adjust,[.45,.45,.9,1.])
        np.testing.assert_allclose(a.split,[2,2,1,1])
        self.assertAlmostEqual(a.div_ratio.loc[JOIN],1/.9)

    def test_preserve_returns(self):
        dates,obj=self.example()
        a=factors(obj,dates)
        raw=pd.DataFrame(dict(bin=dates+pd.Timedelta(minutes=570),open=[210.,210.,105.,94.5],
                              close=[210.,210.,105.,94.5],volume=[100.,100.,200.,200.]))
        scaled=align(raw,a,dict(symbol="EX",price_ratio=.8,vol_ratio=3))
        np.testing.assert_allclose(scaled.open,75.6)
        np.testing.assert_allclose(scaled.volume,600.)
        self.assertTrue(scaled.timestamp_utc.str.endswith("14:30:00Z").all())
        self.assertTrue(scaled.bar_start_et.eq("09:30:00").all())
        np.testing.assert_allclose(scaled.close/scaled.open,raw.close/raw.open)

    def test_reject_hidden_change(self):
        dates,obj=self.example()
        obj["events"]["dividends"]={}
        with self.assertRaises(ValueError):
            factors(obj,dates)

    def test_missing_daily(self):
        dates,obj=self.example()
        obj["rows"]=obj["rows"][1:]
        with self.assertRaises(ValueError):
            factors(obj,dates)


if __name__=="__main__":
    unittest.main()
