"""5C routing invariants on synthetic news with no dependency on the archive."""
import unittest

import numpy as np
import pandas as pd

from scripts import news5_route as r


def item(uid="one", text="A", visible=("AAA", "BBB"), tags=(), hour=10):
    rows = []
    for symbol in ["AAA","BBB","CCC","DDD","EEE","FFF"]:
        rows.append(dict(article_id=uid, forecast_date=pd.Timestamp("2025-07-01"),
                         publication=pd.Timestamp("2025-07-01", tz="UTC")+pd.Timedelta(hours=hour),
                         text_sha256=text, sector="industry", stock=symbol,
                         role="C", direct=symbol in set(visible)|set(tags), visible=symbol in visible,
                         sector_raw=True, sector_seen=len(visible)>=2, macro_raw=True, macro_seen=False,
                         tag_only=symbol in tags, clipped_only=False, weight=.6))
    return pd.DataFrame(rows)


def article(uid, spy, broad, text):
    return dict(article_id=uid, forecast_date=pd.Timestamp("2025-07-01"), spy_only=spy,
                publication=pd.Timestamp("2025-07-01T11:00Z"), cutoff=pd.Timestamp("2025-07-01T13:00Z"),
                age=2., weight=.75, broad=broad, broad_text=broad, afterclose=True, text_sha256=text)


class TestRoute(unittest.TestCase):
    def test_target_retained_with_peer_and_common(self):
        x = r.route_assignments(item()).set_index("stock")
        self.assertEqual(x.at["AAA","peers_seen"],1)
        self.assertEqual(x.at["CCC","peers_seen"],2)
        self.assertTrue(x.at["AAA","common_named"])
        self.assertAlmostEqual(x.at["AAA","w_target"],.2)
        self.assertAlmostEqual(x.at["AAA","w_peer"],.2)
        self.assertAlmostEqual(x.at["AAA","w_industry"],.2)
        self.assertEqual(x.at["CCC","w_target"],0.)
        self.assertEqual(x.at["CCC","w_market"],0.)
        self.assertAlmostEqual(x.at["CCC","w_peer"],.3)

    def test_tag_only_does_not_create_text_or_peer(self):
        x = r.route_assignments(item(visible=(), tags=["DDD"]))
        self.assertTrue(x.unresolved.all())
        self.assertEqual(x.w_peer.sum()+x.w_target.sum(),0.)
        self.assertEqual(x.peer_tag_or_clipped.sum(),5)
        np.testing.assert_allclose(x.w_unresolved, .6)

    def test_one_weight_for_same_text_and_target(self):
        x = r.route_assignments(pd.concat([item("later",hour=11),item("early")]))
        self.assertEqual(x["copy"].sum(),6)
        self.assertEqual(x[x.article_id.eq("later")].budget.sum(),0.)
        np.testing.assert_allclose(x.groupby("stock").budget.sum(),.6)
        grid = x[r.KEY].drop_duplicates()
        extra = grid.assign(forecast_date=pd.Timestamp("2025-07-02"))
        days = r.stock_panel(x, pd.concat([grid,extra]))
        self.assertEqual(len(days),12)
        self.assertEqual(days.visible.sum(),2)
        self.assertEqual(days.selected.eq(0).sum(),6)
        self.assertEqual(days["copy"].sum(),6)
        self.assertAlmostEqual(days.target_relative.sum(),0.)

    def test_incomplete_peer_basket_and_duplicates_rejected(self):
        for table in (item().iloc[:5],pd.concat([item(),item()])):
            with self.assertRaises(ValueError):
                r.route_assignments(table)

    def test_separate_market_queue(self):
        x = r.route_assignments(item())
        a = pd.DataFrame([article("one",True,True,"A"), article("two",True,False,"B"),
                          article("three",False,True,"C"),article("four",False,False,"D"),
                          article("two_duplicate",True,False,"B")])
        q = r.market_queue(a,x)
        self.assertEqual(q.primary.sum(),3)
        self.assertEqual(q.primary_first.sum(),2)
        self.assertEqual(q.wide_first.sum(),3)
        self.assertEqual(q.restored.sum(),2)
        self.assertEqual(q.candidate_weight.sum(),1.5)
        self.assertEqual(q.loc[q.article_id.eq("two_duplicate"),"extract_id"].item(),"two")
        self.assertEqual(len(x),6)
        m = r.market_panel(q,pd.date_range("2025-07-01",periods=2))
        self.assertEqual(m.primary.tolist(),[1,0])
        self.assertEqual(m.wide.tolist(),[2,0])

    def test_reject_late_or_duplicate(self):
        x = r.route_assignments(item())
        a = pd.DataFrame([article("one",True,True,"A")])
        with self.assertRaises(ValueError):
            r.market_queue(pd.concat([a,a]),x)
        with self.assertRaises(ValueError):
            r.market_queue(a.assign(publication=a.cutoff),x)
        with self.assertRaises(ValueError):
            r.market_queue(a.assign(cutoff=a.cutoff+pd.Timedelta(hours=1),age=3.),x)
        with self.assertRaises(ValueError):
            r.market_queue(a.assign(age=4.),x)

    def test_cutoff_rolls_over_dst_weekend(self):
        dates = pd.to_datetime(["2025-03-07","2025-03-10","2025-03-11"])
        stamps = pd.to_datetime(["2025-03-07T13:59:59Z","2025-03-07T14:00:00Z",
                                 "2025-03-10T12:59:59Z","2025-03-10T13:00:00Z"],utc=True)
        mapped = r.cov.dates_for(stamps,dates)
        self.assertTrue(mapped.equals(dates.take([0,1,1,2])))


if __name__=="__main__":
    unittest.main()
