"""Small 5D tests. The snapshot test needs public decisions only."""
import unittest

import numpy as np
import pandas as pd

from scripts import news5_reference as ref, news5_decisions as adj


class ReferenceTests(unittest.TestCase):
    def test_retrieval_is_strict_by_time_and_has_seven_day_limit(self):
        t=pd.to_datetime(["2026-02-01","2026-02-01","2026-02-08","2026-02-16"],utc=True)
        frame=pd.DataFrame(dict(utc=t,title=["Operating margin guidance"]*4,
                                excerpt=["Robotic manufacturing partner agreement"]*4))
        ids,score=ref.context(frame)
        np.testing.assert_array_equal(ids,[-1,-1,0,-1])
        self.assertAlmostEqual(score[2],1.)
        before=ref.context(frame.iloc[:3])
        np.testing.assert_array_equal(before[0],ids[:3])
        np.testing.assert_allclose(before[1],score[:3])

    def test_retrieval_never_returns_irrelevant_input_on_empty_match(self):
        frame=pd.DataFrame(dict(utc=pd.date_range("2026-01-01",periods=2,tz="UTC"),
                                title=["Bucket","Example"],excerpt=["Iron","Water"]))
        np.testing.assert_array_equal(ref.context(frame)[0],[-1,-1])
        with self.assertRaises(ValueError):
            ref.context(frame.iloc[::-1])

    def test_earlier_link_required_for_updates(self):
        r=adj.decode("a009|PFFUXHNE|GILD+AMD|Earlier filing has a new number",{"GILD","AMD"},True)
        self.assertEqual(r["firms"],"AMD+GILD")
        self.assertTrue(adj.signal(r))
        for s in ["PFFUXHNX","PFFRXHND","PFFNXHNE","PFFNXHND","PFFNQHNX"]:
            with self.subTest(s=s), self.assertRaises(ValueError):
                adj.decode(f"a009|{s}|-|Reason",set(),False)

    def test_scope_and_materiality_are_separate(self):
        result=adj.decode("a010|MMFNXHYX|-|Contradictory direction",set(),False)
        self.assertFalse(adj.signal(result))
        self.assertTrue(adj.signal({**result,"conflict":"N"}))
        for code in ("C","R","X"):
            self.assertFalse(adj.signal({**result,"conflict":"N","novelty":code}))
        with self.assertRaises(ValueError):
            adj.decode("a010|MMFNXHNX|SPY|Ticker is a fund",{"NVDA"},False)

    def test_components_include_context_and_keep_earlier_examples(self):
        m=pd.DataFrame([["x","development","c"],["z","evaluation",""],["y","evaluation",""]],
                       columns=["uid","split","context_id"])
        d=pd.DataFrame(dict(title=["alpha","bravo","bravo","delta"],excerpt=["first","same","same","last"],
                            prior_review=[False,True,False,False]),index=["x","c","z","y"])
        result=adj.clusters(m,d)
        self.assertEqual(result.primary.tolist(),[True,False,True])
        self.assertEqual(result.strict.tolist(),[False,False,True])

    def test_constant_code_does_not_establish_kappa(self):
        r=adj.concordance(["N"]*5,["N"]*5)
        self.assertEqual(r["agreement"],1)
        self.assertIsNone(r["kappa"])
        self.assertAlmostEqual(adj.concordance(["F","F","S","S"],["F","S","S","S"])["kappa"],.5)

    def test_frozen_sample_and_agreement(self):
        m=pd.read_csv(ref.ROOT/"manifest.csv",keep_default_na=False)
        reallocated=ref.split_reviews(m.drop(columns=["a","b","replicate"]))
        pd.testing.assert_frame_equal(m,reallocated)
        self.assertEqual(int(m.replicate.sum()),80)
        z=pd.read_csv(ref.ROOT/"labels.csv",keep_default_na=False)
        self.assertEqual(z.uid.tolist(),m.uid.tolist())
        self.assertEqual(len(z[z.adjudicated]),30)
        tr=z[z.primary & z.split.eq("development")]
        te=z[z.primary & z.split.eq("evaluation")]
        self.assertEqual((len(tr),len(te)),(160,133))
        self.assertFalse(set(tr.component)&set(te.component))
        self.assertLess(tr.published.max(),te.published.min())
        self.assertFalse(set(tr.context_id)&set(te.context_id)-{""})

    def test_5c_recovered_links_reconcile(self):
        t=pd.read_csv(ref.ROOT/"route_match.csv")
        self.assertTrue((t.visible_central==t.old_named_central+t.common_named_central).all())
        self.assertTrue(t.visible.le(t.uncapped).all())
        self.assertTrue(t.uncapped_central.le(t.reference).all())
        self.assertEqual(int(t[t.equal].common_named_central.sum()),63)
        self.assertFalse(t[t.restored].selected.any())


if __name__=="__main__":
    unittest.main()
