"""Chronology, weighting and decomposition checks for experiment 1D."""
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from scripts import adapt_fit as a, adapt_replay as r


class Weighting(unittest.TestCase):
    def test_half_lives(self):
        for n in (126,252,504,1008):
            w=a.weights(f"h{n}",np.array([n+1,1]),None,None)
            self.assertAlmostEqual(w.mean(),1)
            self.assertAlmostEqual(w[1]/w[0],2)

    def test_shock_floor(self):
        age=np.array([1500,1500,25])
        vix=np.array([24,25,28])
        w=a.weights("stress",age,None,vix)
        self.assertEqual(w[1],w[2])
        self.assertTrue(.25<w[0]/w[1]<.27)

    def test_maturity(self):
        for age in (np.array([]),np.array([1,0]),np.array([-2])):
            with self.assertRaises(ValueError):
                a.weights("h252",age,None,None)

    def test_missing_local(self):
        scores=a.risk_level(np.array([8.,21.,34.]),np.array([0.,np.nan,.1]),np.array([.3,np.nan,.9]))
        np.testing.assert_allclose(scores,[0,.5,1])
        with self.assertRaises(ValueError):
            a.risk_level(np.array([np.nan]),np.array([.1]),np.array([.9]))

    def test_expert_order(self):
        state=np.array([0,.5,1])
        for name in ("calm","risk","calmtime","risktime"):
            w=a.weights(name,np.ones(3),state,None)
            self.assertTrue((w[2]>w[0])==name.startswith("risk"))
            self.assertAlmostEqual(w.mean(),1)

    def test_weighted_refit(self):
        rng=np.random.default_rng(12)
        d=pd.DataFrame(rng.normal(size=(200,4)),columns=["a","b","c","d"])
        d["label"]=d.a*.12+d.c*.08+rng.normal(size=200)*.05
        i,j,k=d.index[:110],d.index[110:150],d.index[150:]
        w=a.weights("h126",110-np.arange(110),None,None)
        rw=a.weights("h126",150-np.arange(150),None,None)
        point,meta=a.fit(d,list("abcd"),"label",False,i,j,k,w,rw)
        x=d[list("abcd")].to_numpy()
        mu=np.average(x[:150],axis=0,weights=rw)
        z=(x-mu)/np.average((x[:150]-mu)**2,axis=0,weights=rw)**.5
        model=Lasso(alpha=meta["alpha"],tol=1e-8,max_iter=100000)
        model.fit(z[:150],d.label[:150],sample_weight=rw)
        np.testing.assert_allclose(point,model.predict(z[150:]),atol=1e-5)
        d.loc[k,"label"]=1.e6
        changed,_=a.fit(d,list("abcd"),"label",False,i,j,k,w,rw)
        np.testing.assert_array_equal(changed,point)


class Online(unittest.TestCase):
    def setUp(self):
        self.starts=np.arange(201)
        self.ends=self.starts+4
        self.rows=np.arange(160,201)
        self.errors=np.random.default_rng(10).normal(size=(201,6,2))
        self.sector=np.kron(np.eye(2),np.ones((3,3))/3)

    def predict(self):
        return r.online_levels(self.starts,self.ends,self.errors,self.rows,self.sector)

    def test_incomplete_labels(self):
        values,alarms,last=self.predict()
        self.errors[171:]=1e5
        after,new,_=self.predict()
        ix=self.starts[self.rows]<=self.ends[171]
        for k in values:
            np.testing.assert_allclose(values[k][ix],after[k][ix],atol=1e-12)
        np.testing.assert_array_equal(alarms[ix],new[ix])
        np.testing.assert_array_equal(last,self.starts[self.rows]-1)

    def test_benchmark_and_frozen(self):
        out,_,_=self.predict()
        np.testing.assert_allclose(out["online_equal"][-1],self.errors[:196].mean(0))
        for k in (63,252):
            np.testing.assert_allclose(out[f"online{k}"][0],out[f"frozen{k}"][-1])

    def test_components(self):
        out,_,_=self.predict()
        split=out["split"]
        np.testing.assert_allclose(split.mean(1),out["online21"].mean(1))
        np.testing.assert_allclose(split-self.sector@split,out["online252"]-self.sector@out["online252"])
        mid=out["online63"]
        np.testing.assert_allclose(self.sector@split-split.mean(1,keepdims=True),self.sector@mid-mid.mean(1,keepdims=True))

    def test_short_sample(self):
        self.rows=np.arange(30,102)
        with self.assertRaises(ValueError):
            self.predict()


if __name__=="__main__":
    unittest.main()
