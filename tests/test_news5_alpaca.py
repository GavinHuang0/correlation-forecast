"""5F Alpaca tests use no API credentials or network."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import news5_alpaca as exp
from scripts import news5_alpaca_fetch as get


class TestAlpacaNews(unittest.TestCase):
    def test_query_fixed_and_market_data_only(self):
        p=get.parameters("2026-tail")
        self.assertEqual(get.URL,"https://data.alpaca.markets/v1beta1/news")
        self.assertEqual(len(p["symbols"].split(",")),30)
        self.assertEqual(p["limit"],50)
        self.assertEqual(p["sort"],"asc")
        self.assertEqual(p["include_content"],"false")
        self.assertEqual(p["end"],"2026-07-07T23:59:59Z")
        self.assertIsNone(get.NoRedirect().redirect_request())

    def test_late_edits_stay_excluded_even_when_weekend_crosses(self):
        created=pd.to_datetime(["2026-05-01T12:15Z","2026-05-01T13:00Z","2026-05-01T12:45Z"],utc=True)
        updated=pd.to_datetime(["2026-05-01T13:00Z","2026-05-04T12:15Z","2026-05-01T12:59Z"],utc=True)
        a=pd.DataFrame(dict(created=created,updated=updated))
        days=pd.to_datetime(["2026-05-01","2026-05-04"])
        b=exp.timing(a,days,0)
        self.assertEqual(list(b.eligible),[False,True,True])
        self.assertEqual(b.forecast_date.tolist(),[days[0],days[1],days[0]])
        self.assertEqual(exp.timing(a,days,15).eligible.tolist(),[False,True,False])

    def test_foreign_collisions(self):
        self.assertFalse(exp.check_firm("EOG","Eco (Atlantic) exercises options"))
        self.assertFalse(exp.check_firm("MRK","Merck KGaA presents data"))
        self.assertTrue(exp.check_firm("MRK","Merck & Co."))
        self.assertTrue(exp.check_firm("EOG","EOG Resources, Inc."))

    def test_no_future_deduplication(self):
        t=pd.to_datetime(["2026-05-01T12:00Z","2026-05-01T12:45Z","2026-05-01T13:04Z",
                          "2026-05-01T13:32Z","2026-05-05T13:00Z"],utc=True)
        a=pd.DataFrame(dict(created=t,updated=t,title=["Shared title of the same market report"]*5,
                            text=["Unchanged details"]*5,alpaca=[True,True,False,True,True],
                            key=["A1","A2","M1","A3","A4"],source=["a","a","m","a","a"],
                            title_key=["same"]*5,url_key=[""]*5,clean=[{"A"}]*5))
        a=exp.timing(a,pd.to_datetime(["2026-05-01","2026-05-04","2026-05-05","2026-05-06"]),0)
        got,_=exp.duplicate_map(a)
        self.assertFalse(got.loc["A1","internal"])
        self.assertFalse(got.loc["A1","cross"])
        self.assertTrue(got.loc["A2","internal"])
        self.assertTrue(got.loc["A3","cross"])
        self.assertFalse(got.loc["A4","cross"])
        self.assertFalse(got.loc["A4","internal"])

    def test_missing_days_retained(self):
        q=pd.read_csv(exp.ROOT/"daily.csv")
        self.assertEqual(q.forecast_date.nunique(),41)
        self.assertTrue(q.groupby("stock").size().eq(41).all())
        np.testing.assert_array_equal(q.legacy,q.massive)
        np.testing.assert_array_equal(q.added,~q.massive & q.alpaca_clean)
        np.testing.assert_array_equal(q.union,q.massive | q.added)
        self.assertEqual(int(q.added.sum()),427)
        self.assertTrue((~q.strict | q.alpaca_clean).all())

    def test_snapshot_access_boundary_and_review(self):
        info=json.loads((exp.ROOT/"audit.json").read_bytes())
        records=pd.read_csv(exp.ROOT/"review.csv")
        self.assertEqual(info["probe"]["source"],"fiscal.ai")
        self.assertEqual(info["probe"]["first"],"2026-04-29T02:31:18Z")
        self.assertEqual(len(records),info["review_rows"])
        self.assertFalse(records.duplicated(["stock","day"]).any())
        self.assertTrue(records.groupby("stock").size().loc[get.THIN].eq(8).all())
        self.assertTrue(records.category.eq("issuer").sum()==24)


if __name__=="__main__":
    unittest.main()
