"""Publication cutoff, overlap and coverage controls for experiment 5A."""
import unittest
import pandas as pd
from scripts.news5_coverage import dates_for,repeats,exact_and_near,has_name,zero_run


class TestArchive(unittest.TestCase):
    def test_strict_cut_and_weekend_after_dst_change(self):
        days=pd.DatetimeIndex(["2025-03-07","2025-03-10","2025-03-11"])
        pub=pd.DatetimeIndex(["2025-03-07 13:59:59","2025-03-07 14:00:00",
                              "2025-03-10 12:30:00","2025-03-10 13:00:00",
                              "2025-03-11 13:00:00"],tz="UTC")
        self.assertEqual(dates_for(pub,days).tolist(),[days[0],days[1],days[1],days[2],pd.NaT])
        self.assertEqual(dates_for(pub,days,30).tolist(),[days[1],days[1],days[2],days[2],pd.NaT])

    def test_only_previous_near_or_exact(self):
        x=["one two three four five six seven eight nine ten",
           "ten nine eight seven six five four three two zero",
           "ONE! two three FOUR five six seven eight nine ten", "short title", "short title",
           "one two three four five six seven eight nine ten"]
        stamp=pd.Timestamp("2026-01-01",tz="UTC")+pd.to_timedelta([1,2,25,27,28,101],unit="h")
        self.assertEqual(repeats(x,stamp,stamp.normalize(),6).astype(int).tolist(),
                         [[0,0,0],[1,0,1],[1,1,0],[0,0,0],[1,1,1],[0,0,0]])

    def test_provider_matches_use_union(self):
        x=pd.DataFrame(dict(article_id=["z","y"],url=["a","b"],title=["first test","second test"],
                            publisher=["source","source"],utc=pd.date_range("2026-03-03",periods=2,tz="UTC")))
        y=x.assign(url=["a","c"])
        a=exact_and_near(pd.concat([y,y]),x)
        self.assertEqual((a["alpha_rows"],a["alpha_urls"],a["same_url"],a["url_title_or_near"]),(4,2,1,2))

    def test_alias_caution_and_runs(self):
        aliases={"C":["Citigroup"],"AMD":["Advanced Micro Devices"]}
        self.assertFalse(has_name("class C shares","C",aliases))
        self.assertTrue(has_name("$C shares","C",aliases))
        self.assertTrue(has_name("Citigroup update","C",aliases))
        self.assertTrue(has_name("AMD accelerator","AMD",aliases))
        self.assertFalse(has_name("unrelated AMDX","AMD",aliases))
        self.assertEqual(zero_run([0,0,1,2,0,0,0]),3)


if __name__=="__main__":
    unittest.main()
