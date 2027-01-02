import unittest

import numpy as np
import pandas as pd

from scripts import adapt_pilot as pilot
from scripts.adapt_pilot_fetch import aggregate, ET, NAMES


class HistoricalPilotTests(unittest.TestCase):
    def test_calendar(self):
        dates,intervals = pilot.grid("2015-01","2015-12")
        self.assertEqual(len(dates),252)
        self.assertEqual(len(intervals),252*26-2*12)
        self.assertEqual(len(intervals[intervals.normalize()==pd.Timestamp("2015-12-24")]),14)
        self.assertNotIn(pd.Timestamp("2015-07-03"),dates)
        self.assertEqual(len(pilot.grid("2008-08","2008-12")[0]),106)

    def test_aggregation_missing_bins_and_open(self):
        ts = pd.to_datetime(["2015-01-05 09:29", "2015-01-05 09:30", "2015-01-05 09:43",
                             "2015-01-05 10:01","2015-01-05 10:14","2015-01-05 16:00",
                             "2015-01-06 09:30"]).tz_localize(ET)
        a = pd.DataFrame(dict(timestamp=ts.tz_convert("UTC"),ticker=NAMES[0],
                              open=[20,3,1,4,5,8,1],close=[1,4,6,5,6,8,3]))
        b = aggregate(a)
        self.assertEqual(len(b),3)
        index = pd.DatetimeIndex(pd.to_datetime(["2015-01-05 09:30","2015-01-05 09:45",
                                                 "2015-01-05 10:00","2015-01-06 09:30"]))
        r = pilot.interval(b,index)
        np.testing.assert_allclose(r[NAMES[0]],[np.log(2),np.nan,np.nan,np.log(3)])
        with self.assertRaises(ValueError):
            aggregate(pd.concat([a,a]))

    def test_labels_and_common_eligibility(self):
        rng = np.random.default_rng(991)
        sessions = pd.bdate_range("2015-01-05",periods=7)
        idx = pd.DatetimeIndex(np.concatenate([
             pd.date_range(t+pd.Timedelta(minutes=570),periods=26,freq="15min").values for t in sessions]))
        r = pd.DataFrame(rng.normal(0,.003,(len(idx),len(NAMES))),index=idx,columns=NAMES)
        r.iloc[5*26+3,4] = np.nan
        labels = pilot.build_labels(r,sessions)
        x = labels[labels.stock==NAMES[0]].reset_index(drop=True)
        own = r.iloc[:130,0].values
        peer = np.log1p(np.expm1(r.iloc[:130,1:6].values).mean(axis=1))
        expected = np.dot(own,peer)/np.sqrt(np.dot(own,own)*np.dot(peer,peer))
        self.assertAlmostEqual(expected,x.target_loo_t2_correlation.iloc[0])
        self.assertAlmostEqual(expected,x.loo_rth_rc_w.iloc[5])
        self.assertTrue(np.isnan(x.target_etf_t2_correlation.iloc[1]))
        self.assertTrue(np.isnan(x.target_loo_t2_correlation.iloc[1]))
        self.assertTrue(np.isnan(x.target_etf_t1_correlation.iloc[5]))
        self.assertTrue(np.isnan(x.target_loo_t1_correlation.iloc[5]))

    def test_label_maturity(self):
        x = pd.DataFrame(dict(forecast_date=pd.to_datetime(["2022-01-04"]),
                              end=pd.to_datetime(["2022-01-10"])))
        with self.assertRaises(ValueError):
            pilot.estimate(x,x)


if __name__=="__main__":
    unittest.main()
