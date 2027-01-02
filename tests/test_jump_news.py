"""Publication windows, duplicate handling and lexical features for broad news."""
import unittest

import numpy as np
import pandas as pd

from scripts import jump_news as j


def frame(times, titles):
    return pd.DataFrame(dict(provider_article_id=np.arange(len(times)),
                             publication=pd.to_datetime(times,utc=True), title=titles,
                             normalized_title_cluster_id=titles, description="",
                             query_tickers="SPY;NVDA;XOM"))


class JumpNewsTests(unittest.TestCase):
    def setUp(self):
        self.sessions = pd.DatetimeIndex(["2024-03-08","2024-03-11","2024-03-12"])
        self.closes = (self.sessions+pd.Timedelta(hours=16)).tz_localize(j.ZONE)

    def assign(self, a):
        x = j.assign(a,self.sessions,self.closes,1)
        return pd.concat([x.drop(columns="title"),j.classify(x)],axis=1)

    def test_dst_weekend_and_cutoff_boundary(self):
        times = ["2024-03-08 13:59:59Z","2024-03-08 14:00:00Z","2024-03-11 12:44:59Z",
                 "2024-03-11 12:45:00Z","2024-03-11 12:59:59Z","2024-03-11 13:00:00Z",
                 "2024-03-12 13:00:00Z"]
        d = self.assign(frame(times,list("ABCDEFG")))
        primary = j.aggregate(d,self.sessions[1:],15)
        other = j.aggregate(d,self.sessions[1:],0)
        self.assertEqual(list(primary.n_count),[2,1])
        self.assertEqual(list(other.n_count),[4,1])
        self.assertAlmostEqual(d.age.iloc[0],71)
        self.assertEqual(d.age.iloc[-1],24)

    def test_duplicate_titles_and_exact_half_life(self):
        times = ["2024-03-11 01:00:00Z","2024-03-11 02:00:00Z","2024-03-12 01:00:00Z"]
        d = self.assign(frame(times,["Fed cuts rates"]*3))
        self.assertEqual(d.duplicate.sum(),1)
        scores = j.aggregate(d,self.sessions[1:],15)
        np.testing.assert_allclose(scores.n_macro, np.log1p(.5))
        np.testing.assert_allclose(scores.n_spy, np.log1p(1))
        self.assertTrue(scores.n_available.all())

    def test_preview_and_routine_are_not_fresh(self):
        titles = ["CPI higher than expected", "Preview of the Fed", "Tariff recap",
                  "S&P 500 futures plunge", "Issuer earnings exceed expectations"]
        d = self.assign(frame(["2024-03-11 10:00:00Z"]*5,titles))
        self.assertEqual(list(d.fresh), [True,False,False,True,False])
        self.assertEqual(list(d.surprise),[True,False,False,False,False])
        self.assertEqual(list(d.riskoff),[False,False,False,True,False])

    def test_early_close_and_coverage_flag(self):
        self.closes = self.closes - pd.Timedelta(hours=3)
        d = self.assign(frame(["2024-03-08 18:15:00Z"],["Inflation report"]))
        self.assertTrue(d.fresh.iloc[0])
        q = j.aggregate(d,self.sessions[1:],15)
        self.assertEqual(list(q.n_available),[True,False])
        self.assertEqual(q.n_count.iloc[1],0)
        with self.assertRaises(ValueError):
            j.aggregate(d,self.sessions[1:],-1)

    def test_ineligible_headline_cannot_affect_primary_signals(self):
        times = ["2024-03-11 12:00:00Z","2024-03-11 12:50:00Z"]
        x = frame(times,["Recession fears", "Wall Street stocks tumble"])
        before = j.aggregate(self.assign(x),self.sessions[1:],15)
        x.loc[1,"description"] = "Unexpected Fed rate cut and inflation surge"
        after = j.aggregate(self.assign(x),self.sessions[1:],15)
        pd.testing.assert_frame_equal(before,after)
