"""Quantitative benchmark invariants. No raw research archive needed for unit tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scripts import selection_benchmark as bench
from scripts.selection_panel import adapt,choose_weights,MENU,WINDOWS,DATE
from scripts.selection_freeze import publish
from scripts.selection_reports import refit
from scripts.macro_stock import BASE


def folds():
    dates=pd.to_datetime(["2024-07-01","2025-01-02","2025-07-01","2026-01-02"])
    p=pd.DataFrame(dict(target="t1_loo",forecast_date=dates,end_date=dates,fold=WINDOWS,
                        actual_fisher_z=[0.,1.,0.,1.],extended=False))
    for i,k in enumerate(MENU):
        p[k]=.1*i
    return p


def snapshot():
    d=folds()
    d["sector"]="Energy"
    d["stock"]="XOM"
    d["protected"]=False
    d["benchmark_z"]=.18
    d["benchmark_rho"]=np.tanh(.18)
    d["previous_2c_z"]=.12
    return d[bench.FIELDS].copy()


class TestMixture(unittest.TestCase):
    def test_simplex_and_ties(self):
        np.testing.assert_array_equal(choose_weights(np.ones((12,4))),np.full(4,.25))
        e=np.random.default_rng(123).normal(size=(40,4))
        w=choose_weights(e)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertTrue((w>=0).all())
        penalty=np.mean((e-e.mean(axis=1,keepdims=True))**2)
        def objective(a):
            return np.mean((e@a)**2)+penalty*np.sum((a-.25)**2)
        for candidate in np.vstack([np.full(4,.25),np.eye(4),np.random.default_rng(411).dirichlet(np.ones(4),100)]):
            self.assertLessEqual(objective(w),objective(candidate)+1e-13)
        np.testing.assert_allclose(choose_weights(e[:,::-1]),w[::-1],rtol=0,atol=1e-12)

    def test_earlier_labels_only(self):
        a=folds()
        b=folds()
        b.loc[2:,"actual_fisher_z"]=500.
        adapt(a)
        adapt(b)
        for k in ("past_best","past_weights"):
            np.testing.assert_array_equal(a[k].iloc[:3],b[k].iloc[:3])
            self.assertEqual(a[k][0],a.current[0])

    def test_late_label_rejected(self):
        x=folds()
        x.loc[0,"end_date"]=x.loc[1,DATE]
        with self.assertRaises(ValueError):
            adapt(x)

    def test_guarded_earnings(self):
        x=folds()
        x.loc[2,"extended"]=True
        x.loc[2,"current"]=.7
        log=pd.DataFrame(adapt(x))
        self.assertTrue((log.iloc[-2:].used_rows==2).all())
        self.assertEqual(x.past_weights[2],.7)
        self.assertEqual(x.past_best[2],.7)

    def test_prices_do_not_require_surveys(self):
        data=folds()
        day=pd.Timestamp("2024-02-12")
        d=pd.concat([data.iloc[:1].assign(forecast_date=day,end_date=day,fold="fold_09"),data])
        d["resid"]=np.arange(5,dtype=float)
        x=d[[DATE]].reset_index(drop=True)
        x[BASE]=0.
        x["report"]=1.
        x["ppi_known"]=x["ppi_z"]=x["ppi_abs"]=0.
        original,log=refit(d,x)
        self.assertTrue(log.reports.eq(1).all())
        x["ppi_known"]=1.
        x["ppi_z"]=x["ppi_abs"]=np.arange(5,dtype=float)
        changed,_=refit(d,x)
        np.testing.assert_array_equal(original.prices,changed.prices)


class TestFrozen(unittest.TestCase):
    def test_rejects_lookahead_columns_and_guard_changes(self):
        d=snapshot()
        bench.check(d,"t1_loo")
        with self.assertRaises(ValueError):
            bench.check(d.assign(jump=True),"t1_loo")
        with self.assertRaises(ValueError):
            bench.check(d.assign(protected=True),"t1_loo")

    def test_alignment_and_missing_key(self):
        d=snapshot()
        x=d[bench.KEY].iloc[::-1].copy()
        with patch.object(bench,"load",return_value=d):
            result=bench.attach(x,"t1_loo")
            self.assertEqual(result[DATE].tolist(),x[DATE].tolist())
            with self.assertRaises(ValueError): bench.attach(x.iloc[:-1],"t1_loo")
            with self.assertRaises(ValueError): bench.attach(x.assign(stock="COP"),"t1_loo")
            with self.assertRaises(ValueError): bench.attach(x.assign(extended=True),"t1_loo")

    def test_immutable_version(self):
        with tempfile.TemporaryDirectory() as path:
            out=Path(path)/"v1.csv"
            publish(out,"one")
            publish(out,"one")
            with self.assertRaises(ValueError): publish(out,"two")
            self.assertEqual(out.read_bytes(),b"one")


if __name__=="__main__":
    unittest.main()
