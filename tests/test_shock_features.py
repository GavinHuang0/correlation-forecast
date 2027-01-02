"""Exchange timing, missingness and leave-one-out checks for experiment 2A."""
import unittest

import numpy as np
import pandas as pd

from scripts import shock_features as f


def frame(times, opens, closes):
    et = pd.DatetimeIndex(times)
    return pd.DataFrame({"timestamp_utc":et.tz_localize("America/New_York").tz_convert("UTC"),
                         "bar_start_et":et.strftime("%H:%M:%S"), "trade_date":et.normalize(),
                         "open":opens, "close":closes, "symbol":"SPY"})


class TestShocks(unittest.TestCase):
    def test_buffer_and_daylight_savings(self):
        days=pd.DatetimeIndex(["2024-03-08","2024-03-11"])
        x=frame([f"{d.date()} {time}" for d in days for time in ("08:15","08:30","08:45")],
                [98,100,101]*2,[100,101,900]*2)
        a=f.premarket(x,days,["SPY"])
        np.testing.assert_array_equal(a["last"].SPY,[101,101])
        np.testing.assert_array_equal(a["count"].SPY,[2,2])
        np.testing.assert_allclose(a["path"].SPY,np.hypot(np.log(100/98),np.log(101/100)))
        x.loc[x.bar_start_et.eq("08:45:00"),"close"]=1.
        b=f.premarket(x,days,["SPY"])
        for name in a:
            pd.testing.assert_frame_equal(a[name],b[name])

    def test_missing_endpoints(self):
        days=pd.DatetimeIndex(["2025-01-02","2025-01-03","2025-01-06"])
        x=frame(["2025-01-02 08:15","2025-01-06 08:30"],[9,10],[10,11])
        result=f.premarket(x,days,["SPY"])
        np.testing.assert_allclose(result["age"].SPY,[15,np.nan,0])
        np.testing.assert_allclose(result["last"].SPY,[10,np.nan,11])
        np.testing.assert_allclose(result["before"].SPY,[10,np.nan,np.nan])
        np.testing.assert_allclose(result["after"].SPY,[np.nan,np.nan,11])
        strict=f.fresh_only(result)
        np.testing.assert_allclose(strict["last"].SPY,[np.nan,np.nan,11])
        np.testing.assert_allclose(strict["age"].SPY,[np.nan,np.nan,0])
        np.testing.assert_allclose(strict["path"].SPY,[np.nan,np.nan,np.log(11/10)])
        np.testing.assert_allclose(strict["count"].SPY,[1,0,1])

    def test_invalid_minute_or_duplicate(self):
        days=pd.DatetimeIndex(["2024-05-01"])
        for times in (["2024-05-01 08:31"],["2024-05-01 08:15"]*2):
            with self.assertRaises(ValueError):
                f.premarket(frame(times,9.,10.),days,["SPY"])

    def test_peers(self):
        d=pd.DataFrame([[5.,1.,-1.,np.nan],[4.,np.nan,2.,np.nan]],columns=list("ABCD"))
        center,spread,breadth=f.peer_stats(d)
        self.assertEqual(center.A[0],0.)
        self.assertEqual(spread.A[0],1.)
        self.assertEqual(breadth.A[0],0.)
        self.assertTrue(np.isnan(center.A[1]))
        self.assertEqual(center.B[1],3.)
        d.loc[0,"A"]=-3.
        for old,new in zip((center,spread,breadth),f.peer_stats(d)):
            pd.testing.assert_series_equal(old.A,new.A)

    def test_short_session_and_future_bars(self):
        days=pd.bdate_range("2024-10-23",periods=23)
        records=[(str(day.date()),"09:30","13:00" if k==20 else "16:00") for k,day in enumerate(days)]
        _,stamps,counts=f.grid.schedule(records)
        close=np.exp(np.r_[.01*np.ones(counts[:21].sum()),.02*np.ones(counts[21:].sum())])
        bars=frame(stamps.tz_convert("America/New_York").tz_localize(None),1.,close)
        a,b,lag,n=f.rth(bars,records,days[-2:],["SPY"])
        self.assertEqual(n,1)
        np.testing.assert_allclose(a.SPY,np.exp([.01,.02]))
        np.testing.assert_allclose(b.SPY,[.01,np.sqrt((20*.01**2+.02**2)/21)])
        np.testing.assert_array_equal(lag,days[-3:-1])
        bars.loc[bars.trade_date.eq(days[-2]),"close"]=100.
        changed=f.rth(bars,records,days[-2:],["SPY"])
        self.assertEqual(changed[0].SPY.iloc[0],a.SPY.iloc[0])
        self.assertEqual(changed[1].SPY.iloc[0],b.SPY.iloc[0])


if __name__=="__main__":
    unittest.main()
