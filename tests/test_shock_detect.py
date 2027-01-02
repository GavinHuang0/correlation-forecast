"""Checks for 2B input timing, model training and episode counting."""
import unittest

import numpy as np
import pandas as pd

from scripts import shock_detect as d, shock_detect_scores as scores
from scripts.shock_detect_history import moments
from scripts.shock_detect_calibration import adjust


class TestMarketWarnings(unittest.TestCase):
    def test_window_excludes_origin_and_censors_gaps(self):
        a=np.array([[[1., x],[x,1.]] for x in range(6)])
        a[:,0,1]/=10
        a[:,1,0]/=10
        a[3]=np.nan
        prior=pd.Series(moments(a,["A","B"],2)).shift(2)
        np.testing.assert_allclose(prior,[np.nan,np.nan,.05,.15,np.nan,np.nan])

    def test_ranks_are_trailing(self):
        x=np.array([0.,1.,2.,1.,3.,.2,.4])
        rank,alerts=d.trailing(x,3)
        self.assertTrue(np.isnan(rank[:3]).all())
        self.assertEqual(rank[3],.5)
        self.assertEqual(rank[4],1.)
        self.assertTrue(alerts[4])
        self.assertFalse(alerts[3])
        np.testing.assert_array_equal(d.trailing(x[:-1],3)[0],rank[:-1])
        self.assertFalse(d.trailing(np.ones(11),10)[1].any())
        with self.assertRaises(ValueError):
            d.trailing([0,np.nan,1],2)

    def test_label_completion_and_no_future_use(self):
        dates=pd.bdate_range("2022-11-01","2026-06-30")
        rng=np.random.default_rng(114)
        d0=pd.DataFrame(rng.uniform(0,.5,size=(len(dates),len(d.jt.PRICE))),columns=d.jt.PRICE)
        d0[d.DATE]=dates
        d0["actual5"]=rng.uniform(0,.5,size=len(dates))
        night=pd.DataFrame(rng.normal(size=(len(dates),len(d.NIGHT))),columns=d.NIGHT)
        night[d.DATE]=dates
        data=d.panel(5,d0,night)
        self.assertTrue((data.end_date.dt.year==data[d.DATE].dt.year).all())
        self.assertTrue(((data.end_date.dt.month>6)==(data[d.DATE].dt.month>6)).all())
        pred,records=d.fit(data,5)
        self.assertTrue(all(r["last"]<r["test_start"] for r in records))
        data.loc[data.fold.eq(13),["event","actual"]]=[False,.3]
        changed,_=d.fit(data,5)
        np.testing.assert_array_equal(pred.primary,changed.primary)
        np.testing.assert_allclose(pred.primary,(pred.lag+pred.night)/2.)

    def test_strict_advance(self):
        dates=pd.bdate_range("2025-01-02",periods=16)
        one=pd.DataFrame(dict(forecast_date=dates,event=False))
        one.loc[[4,11],"event"]=True
        d5=pd.DataFrame(dict(forecast_date=dates[:-4],session=np.arange(12),
                             end_date=dates[4:],event=False))
        d5.loc[[0,1,4,11],"event"]=True
        groups=scores.episodes(d5,one,5)
        self.assertEqual(len(groups),2)
        np.testing.assert_array_equal(groups[0][1],[0,1])
        self.assertEqual(groups[1][-1]["lead_possible"],0)

    def test_calibration_ignores_unfinished_windows(self):
        dates=pd.bdate_range("2025-01-02",periods=20)
        hist=pd.DataFrame(dict(forecast_date=dates[:-4],session=np.arange(16),
                               end_date=dates[4:],event=False))
        full=hist[[d.DATE]].iloc[6:].copy().assign(p=.15)
        x=adjust(full,hist,5)
        self.assertEqual(x.prior_count.to_list(),[0,0,0,0,0,1,2,3,4,5])
        hist.loc[6,"event"]=True
        y=adjust(full,hist,5)
        np.testing.assert_array_equal(x.calibrated[:5],y.calibrated[:5])
        self.assertGreater(y.calibrated[5],x.calibrated[5])
        self.assertTrue((x.last_oos.dropna()<x.forecast_date.iloc[5:]).all())


if __name__=="__main__":
    unittest.main()
