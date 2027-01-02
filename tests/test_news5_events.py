"""Visibility checks without provider data."""
import unittest
import numpy as np
import pandas as pd
from scripts.news5_events import broad,aggregate,match,within_sector,DAY


class EventTests(unittest.TestCase):
    def test_topic_does_not_require_an_outcome(self):
        texts=pd.Series(["Yield on a single utility", "Tariffs to be announced tomorrow",
                         "Wall Street tumbles", "A software company tumbles"])
        self.assertEqual(broad(texts).tolist(),[False,True,True,False])

    def test_buffer_routing_and_late(self):
        days=pd.date_range("2025-01-06",periods=3)
        data=pd.DataFrame({DAY:days[:2],"age":[.25,1.],"afterclose":True,
                          "headline":True,"selected":[True,False],"semantic":[True,False],
                          "fresh":True,"trade":False,"model_cue":[True,False],"excerpt":True,"sectors":[1,0]})
        late=pd.Series([1,1,1],index=days)
        q=aggregate(data,days,late)
        self.assertEqual(q.raw.tolist(),[1,1,0])
        self.assertEqual(q.selected.tolist(),[1,0,0])
        self.assertEqual(q.selected_0845.tolist(),[0,0,0])
        self.assertEqual(q.to_all.tolist(),[0,0,0])
        self.assertEqual(q.lost_all.tolist(),[False,True,False])
        self.assertEqual(q.intraday_only.tolist(),[False,False,True])

    def test_ordinary_dates_do_not_overlap_cases_or_jumps(self):
        d=pd.DataFrame({"session":[0,4,9,14,19,24],"fold":"first",
                        "jump":[False,True,False,True,False,False]},
                       index=pd.date_range("2025-01-06",periods=6,freq="7D"))
        result=match(d,d.jump,5)
        self.assertEqual(len(result),2)
        self.assertEqual(result.control.nunique(),2)
        self.assertNotIn(d.index[0],result.control.tolist())
        self.assertEqual(result.event.dt.weekday.tolist(),result.control.dt.weekday.tolist())
        d["fold"]=["A","A","B","B","B","B"]
        with self.assertRaises(ValueError):
            match(d,d.jump,5)

    def test_unprotected_peer_comparison(self):
        p=pd.DataFrame({"target":"t1_etf",DAY:pd.Timestamp("2025-01-06"),"sector":"example",
                        "fold":"first","stock":["A","B","C","D"],"resid":[0.,1.,-5.,20.],
                        "protected":[False,False,False,True]})
        c=p[[DAY,"sector","stock"]].assign(visible=[False,True,True,True])
        x=list(within_sector(p,c))
        self.assertEqual(x[0]["fraction"],1.)
        self.assertEqual(x[0]["peers"],.5)
        self.assertEqual(x[1]["sector_days"],1)


if __name__=="__main__":
    unittest.main()
