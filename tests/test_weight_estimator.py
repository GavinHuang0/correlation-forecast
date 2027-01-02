"""Weighting identities including preprocessing, path normalization and model selection."""
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import weight_estimator as est, weight_fit as wf


class WeightTests(unittest.TestCase):
    def test_weighted_median_matches_repetition(self):
        x = np.array([1.,2.,2.,11.,np.nan])
        for w in ([1,1,1,3,1],[1,1,1,4,2],[1,1,0,0,1],[1,3,2,4,1]):
            self.assertEqual(est.median(x,np.asarray(w)*.25),np.nanmedian(np.repeat(x,w)))
        self.assertEqual(est.median(np.array([np.nan]),np.array([.5])),0.)

    def test_scaler_and_path_match_replication(self):
        rng = np.random.default_rng(931)
        x = rng.normal(size=(120,7))
        y = x[:,1]+rng.normal(size=120)
        x[:50:3,0] = np.nan
        x[:,6] = np.nan
        z = rng.normal(size=(24,7))
        z[0,3] = np.nan
        v = z[:,1]+rng.normal(size=24)
        r = rng.integers(1,5,size=len(y))
        u = rng.integers(1,5,size=len(v))
        cols = list("abcdefg")
        train = pd.DataFrame(x,columns=cols).assign(y=y)
        valid = pd.DataFrame(z,columns=cols).assign(y=v)
        tr = train.loc[train.index.repeat(r)]
        va = valid.loc[valid.index.repeat(u)]
        with threadpool_limits(limits=1):
            xt,xv = est.preprocess(x,z,r/4)
            for short in (False,True):
                kind = "elastic_net" if short else "lasso"
                chosen = est.choose_linear(xt,y,xv,v,r/4,u/4,short)
                expected = est.native.base.penalty(tr,va,cols,"y",kind)
                self.assertEqual(chosen,expected)
                actual = est.linear(xt,y,xv,r/4,short,chosen)
                expected_pred = est.core.fit_predict_linear(kind,tr,valid,cols,"y",expected)[0]
                np.testing.assert_allclose(actual,expected_pred,atol=1e-9,rtol=0)

    def test_choice_excludes_test_and_breaks_ties_toward_low_weight(self):
        y = np.array([0.,1.])
        self.assertEqual(wf.select({"w0":y,"w25":y},y)[0],"w0")
        self.assertEqual(wf.select({"w0":y+1,"w25":y},y)[0],"w25")
        with self.assertRaises(ValueError):
            wf.select({"w0":y*np.nan},y)

    def test_zero_weight_cannot_change_imputation_or_fit(self):
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.normal(size=(100,3)),columns=["a","b","y"])
        x.loc[0:5,"b"] = np.nan
        original = np.arange(100)%3!=0
        weights = original.astype(float)
        def predict(df):
            return wf.estimate(df,["a","b"],"y",False,x.index[:60],x.index[60:80],
                           x.index[80:],weights,original,None)
        a = predict(x)
        other = x.copy()
        other.loc[~original & (x.index<80)] += 100
        b = predict(other)
        for i in (0,1):
            np.testing.assert_array_equal(a[i],b[i])
        self.assertEqual(a[2],b[2])
