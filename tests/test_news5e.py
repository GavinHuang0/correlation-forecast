"""Focused tests for the chronological extractor comparison and two-source union."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scripts import news5e_prepare as inputs, news5e_fit as fit, news5e_score as score
from scripts import news5e_infer as infer, news5f_joint as joint


class ExtractorTest(unittest.TestCase):
    def test_firm_marking_and_input_keys(self):
        row=dict(uid="001",published="2026-01-01",title="Alpha signs with XYZ",
                 excerpt="Alpha Inc. ships products.",prior_title="",assigned_stock="PRIVATE",
                 publisher="VENDOR",reason="DISALLOWED",event="X")
        targets=[SimpleNamespace(ticker="ABC",company="Alpha Inc."),SimpleNamespace(ticker="XYZ",company="Example")]
        records=inputs.prepare(pd.DataFrame([row]),targets,{"ABC":["Alpha","Alpha Inc."],"XYZ":["Example"]})
        self.assertEqual([r["key"] for r in records],["001","001_ABC","001_XYZ"])
        self.assertIn("[Alpha Inc.]",records[1]["text"])
        self.assertNotIn("[XYZ]",records[1]["text"])
        for r in records:
            for name in ("PRIVATE","VENDOR","DISALLOWED"):
                self.assertNotIn(name,infer.question(r))

    def test_equal_timestamps_are_ineligible(self):
        r=dict(uid="x",published="2026-01-03",title="Now",excerpt="X",prior_title="Earlier",
               prior_published_at_utc="2026-01-03",prior_excerpt="Y")
        with self.assertRaises(ValueError):
            inputs.prepare(pd.DataFrame([r]),[],{})

    def test_answer_reversal(self):
        d={"task":"firm","text":"Example"}
        self.assertIn("A. Incidental",infer.question(d))
        self.assertIn("B. Incidental",infer.question(d,True))

    def test_chronology_and_component_purge(self):
        m=pd.DataFrame(dict(split=["development"]*5+["evaluation"]*2,uid=list("abcdefg"),
                         day=["2026-"+x for x in ["01-15","01-22","02-10","03-05","03-13","04-20","05-01"]],
                         component=[1,2,2,1,3,4,2],primary=[True]*6+[False]))
        data=fit.splits(m,"primary")
        self.assertEqual(data[0][0].tolist(),[0])
        self.assertEqual(data[1][0].tolist(),[1,2])
        self.assertEqual(len(data[2][0]),5)
        m.loc[5,"component"]=3
        with self.assertRaises(ValueError):
            fit.splits(m,"primary")

    def test_dev_only_fitting(self):
        x=np.random.default_rng(42).normal(size=(20,6))
        y=np.tile([0,1],10)
        tr=np.arange(12)
        te=np.arange(12,20)
        p=fit.fit(fit.features(x,tr),y,tr,te,3)
        y[te]=2
        x[-1]*=1000
        p2=fit.fit(fit.features(x,tr),y,tr,te,3)
        np.testing.assert_array_equal(p[:-1],p2[:-1])
        self.assertTrue((p2[:,2]==0).all())

    def test_no_prior_suppresses_updates_and_repeats(self):
        m=pd.DataFrame(dict(context_id=["","k"]))
        y=np.array([[.1,.4,.3,.2,0.]]*2)
        p=fit.restrict("novelty",y,m)
        np.testing.assert_allclose(p[1],y[1])
        for t in fit.GRID:
            q=fit.scaled(p,t)
            np.testing.assert_array_equal(q.argmax(1),[3,1])
            self.assertEqual(q[0,[1,2]].sum(),0.)

    def test_sampled_groups_and_brier(self):
        w=score.components(pd.Series([1,1,2,3]))
        np.testing.assert_array_equal(w[:,0],w[:,1])
        y=np.array([1,0,2,2])
        p=np.array([[.3,.6,.1],[.1,.2,.7],[.2,.2,.6],[.1,.6,.3]])
        v=score.measure(y,p,w)[0]
        self.assertAlmostEqual(v[0],f1_score(y,p.argmax(1),average="macro"))
        self.assertAlmostEqual(v[2],np.square(np.eye(3)[y]-p).sum()/len(y))

    def test_conditional_repeat_comparison(self):
        p=pd.DataFrame(dict(actual=[0,1,2],p0=[.4,.8,.2],p1=[.4,.18,.2],p2=[.2,.02,.6]))
        results={name:(t,p) for name,t,p in score.cases(p,"relation")}
        y,prob=results["repeat_given_link"]
        np.testing.assert_array_equal(y,[0,1])
        np.testing.assert_allclose(prob[:,1],[.1,.75])
        self.assertEqual(results["same_event"][0].sum(),2)


class JointCoverageTest(unittest.TestCase):
    def test_overlap_is_counted_once(self):
        x=pd.DataFrame(dict(name=[True,False,False,False],feed=[True,True,False,True],
                           filing=[False,True,True,False],forecast_date=["date"]*4))
        out=joint.summary(x,"feed","filing")
        self.assertEqual(out["union"],4)
        self.assertEqual(out["both"],1)
        self.assertEqual(out["residual_filings"],1)
        partial=joint.summary(x,None,"filing")
        self.assertIsNone(partial["alpaca_added"])
        self.assertEqual(partial["union"],3)


if __name__=="__main__":
    unittest.main()
