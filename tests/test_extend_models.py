"""Checks for experiment 1F.2 cohort and historical comparisons."""
import unittest
import numpy as np
import pandas as pd

from scripts import extend_fit as f, extend_replay as r, extend_verify as v
from scripts.extend_evidence import comparisons
from scripts.extend_panel import merge_older


class TestExtension(unittest.TestCase):
    def setUp(self):
        self.p=pd.DataFrame(dict(forecast_date=pd.to_datetime(["2015-01-05","2016-03-01","2017-02-01",
            "2016-03-01","2015-01-02","2017-12-28","2019-12-02"]),
            sector=["Energy","Energy","Energy",f.SEMI,f.SEMI,f.SEMI,"Health Care"],
            loo_only=[False,False,False,False,True,False,False]))

    def test_eligibility(self):
        expected={"control":[5,6],"short":[2,5,6],"warm":[1,2,5,6],"four":[0,1,2,5,6],
                  "all":[0,1,2,3,5,6],"plus":list(range(7))}
        for case,indices in expected.items():
            self.assertEqual(self.p.index[f.training_mask(self.p,case)].tolist(),indices)
        with self.assertRaises(ValueError):
            f.training_mask(self.p,"unknown")

    def test_sector_isolation(self):
        for t in f.ind.TARGETS:
            self.assertEqual("plus" in r.cases(t),t.endswith("loo"))
            for group,cases in comparisons(t,r.model_tags(t)).items():
                if t.endswith("etf"):
                    self.assertFalse(any("plus" in name for pair in cases for name in pair))
                self.assertEqual(len(cases),len(set(cases)))

    def test_join_and_duplicates(self):
        rows=self.p.drop(columns="loo_only").assign(stock=["A","A","A","B","B","B","C"])
        rows["asof_session"]=rows.forecast_date-pd.Timedelta(days=1)
        ctx=rows[f.ft.KEYS].copy()
        ctx["input"]=1.
        old=rows.iloc[5:].reset_index(drop=True).assign(input=3.)
        result=merge_older(rows.iloc[[0,1,2,3,5]],rows.iloc[[4]],ctx,old)
        self.assertEqual(len(result),7)
        self.assertEqual(result.loo_only.sum(),1)
        self.assertEqual(result.input.tolist(),[1.]*5+[3.]*2)
        with self.assertRaises(ValueError):
            merge_older(rows.iloc[:5],rows.iloc[[4]],ctx,old)
        with self.assertRaises(ValueError):
            merge_older(rows.iloc[:4],rows.iloc[[4]],ctx.iloc[1:],old)

    def test_comparison_arithmetic(self):
        d=pd.DataFrame(dict(sector=["Energy",f.SEMI],stock=["A","B"],actual_fisher_z=[0.,0.],
                            forecast_date=pd.to_datetime(["2020-01-02"]*2),x=[1.,2.],y=[2.,2.]))
        s=pd.DataFrame(dict(scope=["all","other4","semi"],scale=["z"]*3,model=["x"]*3,
                            reference=["y"]*3,gain=[37.5,75.,0.],dates=[1]*3,rows=[2,1,1]))
        self.assertEqual(v.verify_gain(d,s),3)
        s.loc[0,"gain"]=12.
        with self.assertRaises(AssertionError):
            v.verify_gain(d,s)

    def test_frozen_trees(self):
        for t in ("t1_etf","t1_loo"):
            params=f.tuned_params(t)
            for fold,groups in params.items():
                self.assertEqual(len(groups),6)
                for sector,settings in groups.items():
                    self.assertEqual(settings["jobs"],4 if sector=="pooled" else 2)
                    self.assertGreater(settings["trees"],0)


if __name__=="__main__":
    unittest.main()
