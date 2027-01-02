"""Publication and duplicate controls for the Alpha 5F comparison."""
import unittest

import pandas as pd

from scripts import news5_alpha as alpha


class TestAlpha(unittest.TestCase):
    def test_midnight_timestamp_delayed(self):
        values=pd.Series(pd.to_datetime(["2024-07-01T00:00:00Z","2024-07-01T00:00:01Z"]))
        expected=[values[0]+pd.Timedelta(days=1),values[1]]
        self.assertEqual(alpha.conservative_clock(values).tolist(),expected)

    def test_no_suppression_from_future_or_exact_cutoff(self):
        text="new chip maker expands factory capacity five times"
        t=pd.Timestamp("2024-10-15T13:00:00Z")
        mass=pd.DataFrame(dict(utc=[t],title=[text],url=["one"]))
        deadline=pd.Series([t-alpha.HOUR,t,t+alpha.HOUR,t+73*alpha.HOUR,t+73*alpha.HOUR])
        events=[text,text,text,text,text]
        urls=["one","one","two","two","one"]
        actual=alpha.close_match(events,urls,deadline,mass)
        self.assertEqual(actual.tolist(),["distinct","distinct","exact","distinct","url"])

    def test_near_duplicate_not_just_topic(self):
        t=pd.Timestamp("2026-03-02T14:00Z")
        text="maker expands factory capacity for chips today"
        mass=pd.DataFrame(dict(utc=[t],title=[text],url=["one"]))
        versions=[text+" again","maker announces new products for chips today"]
        actual=alpha.close_match(versions,["a","b"],pd.Series([t+alpha.HOUR]*2),mass)
        self.assertEqual(actual.tolist(),["near","distinct"])

    def test_invalid_review_rejected(self):
        base=pd.DataFrame(dict(key=["k"],prior=[""]))
        with self.assertRaises(ValueError):
            alpha.summarize(base,pd.DataFrame(dict(key=["x"],code=["N"])))
        with self.assertRaises(ValueError):
            alpha.summarize(base,pd.DataFrame(dict(key=["k"],code=["R"])))

    def test_published_comparison(self):
        p=pd.read_csv(alpha.ROOT/"panel.csv")
        self.assertFalse(p.duplicated(alpha.KEY).any())
        self.assertTrue((p.extra_unique_alpha==(p.unique_alpha&~p.base)).all())
        self.assertTrue((p.union==(p.unique_alpha|p.base)).all())
        self.assertEqual(int(p.extra_unique_alpha.sum()),99)
        self.assertEqual(len(p),600)
        self.assertEqual(len(pd.read_csv(alpha.ROOT/"review.csv")),99)


if __name__=="__main__":
    unittest.main()
