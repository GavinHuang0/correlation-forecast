import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd

from scripts.news5i_pages import Clocks, score, utc, allowed
from scripts.news5i_eval import roll
from scripts.news5i_regimes import apply_rule
from scripts.news5i_prices import build
from scripts.news5i_versions import Body


class Timing(unittest.TestCase):
    def test_roll_strictly_and_weekend(self):
        days = pd.to_datetime(["2025-03-07","2025-03-10"])
        # 09:00 in New York changes UTC offset over this weekend.
        times = pd.to_datetime(["2025-03-07 12:59:59","2025-03-07 13:00:00",
                                 "2025-03-10 12:00:00"],utc=True)
        a = pd.DataFrame({"article_id":[1,2,3],"extract_id":["a","b","c"],
                          "forecast_date":days[[0,0,1]],"publication":times})
        links = pd.DataFrame({"article_id":[2,3,2,1]})
        observed, pairs, stats = roll(a,links,days,60)
        self.assertEqual(observed.forecast_date.tolist(),days.tolist())
        self.assertEqual(pairs.forecast_date.tolist(),[days[1],days[1],days[0]])
        self.assertEqual(stats,{"excerpts":3,"shifted":2,"beyond":1})
        with self.assertRaises(ValueError):
            roll(a,links,days,-1)

    def test_absolute_clocks(self):
        self.assertIsNone(utc("2025-02-11 08:00"))
        self.assertIsNone(utc("2025-02-11"))
        self.assertEqual(utc("2025-02-11T08:00:00-05:00"),"2025-02-11T13:00:00+00:00")
        parsed = Clocks()
        parsed.feed('<meta property="article:published_time" content="2025-02-11T13:00:00Z">'
                    '<script type="application/ld+json">{"@graph":[{"@type":"NewsArticle",'
                    '"datePublished":"2025-02-11T08:00:00-05:00","dateModified":"2025-02-11T14:00:00Z"},'
                    '{"@type":"VideoObject","datePublished":"2025-02-10T08:00:00Z"}]}</script>')
        self.assertEqual(len(parsed.values["published"]),1)
        self.assertEqual(len(parsed.values["modified"]),1)

    def test_missing_and_ambiguous(self):
        row = SimpleNamespace(rank="012345678901",host="www.fool.com",last_hour=True,half="2025H1",
                              publication=pd.Timestamp("2025-02-11T13:00Z"),cutoff=pd.Timestamp("2025-02-11T14:00Z"))
        absent = score(row,{"values":{},"status":"403"})
        self.assertFalse(absent["within_minute"])
        self.assertFalse(absent["mod_past_cutoff"])
        result = score(row,{"values":{"published":["2025-02-11T13:00Z","2025-02-11T13:45Z"],
                                      "modified":["2025-02-11T14:00Z"]},"status":"200"})
        self.assertTrue(result["conflicting"])
        self.assertFalse(result["pub_known"])
        self.assertTrue(result["mod_past_cutoff"])

    def test_public_hosts(self):
        self.assertTrue(allowed("https://www.fool.com/stocks/"))
        self.assertFalse(allowed("https://www.fool.com.example.com/a"))
        self.assertFalse(allowed("http://www.benzinga.com/news/"))

    def test_alert_rule(self):
        z = np.array([.1,.2,.3])
        v = np.array([.5,.4,.3])
        np.testing.assert_array_equal(apply_rule(z,v,np.array([True,False,True])),[.5,.2,.3])
        with self.assertRaises(ValueError):
            apply_rule(z,v,np.array([1,0,1]))

    def test_body_limits(self):
        b = Body()
        b.feed('<p>outside</p><div id="article-body"><p>First <b>word</b></p>'
               '<div><p>  second  </p></div></div><p>outside</p>')
        self.assertEqual(b.paragraphs,["First word","second"])

    def test_filing_interaction_keeps_own_prices_and_main_terms(self):
        d = pd.DataFrame({"stock":list(range(30)), "sector":np.repeat(np.arange(5),6),
                          "forecast_date":pd.Timestamp("2025-02-11"), "direct_level_issuer":0.})
        prices = d.assign(x_peer=np.arange(30,dtype=float),s_disp=.4,m_abs=.3)
        prices.loc[0,"x_peer"] = np.nan
        cfg = {}
        for minutes in (30,60):
            key = f"m{minutes}_filing_same_date"
            d[key] = d.stock.isin([0,6]).astype(float)
            d[key+"_lag"] = d.stock.eq(7).astype(float)
            cfg[key+"_joint"] = [key,key+"_lag"]
        result, models, _ = build(d,cfg,prices)
        self.assertEqual(result.loc[0,"x_peer_missing"],1.)
        self.assertEqual(result.loc[0,"m30_peer_0"],0.)
        self.assertEqual(result.loc[6,"m30_peer_0"],6.)
        self.assertEqual(result.loc[7,"m30_peer_1"],7.)
        self.assertEqual(result.loc[7,"m30_late"],7.)
        self.assertEqual(models["m30_interaction"][:-1],models["m30_additive"])
        self.assertEqual(models["m30_rotation1"][:-1],models["m30_additive"])
