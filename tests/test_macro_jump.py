"""Independent guards for ex ante jump estimates and ex post attribution."""
import unittest
import pandas as pd
import numpy as np

from scripts import macro_jump as m
from scripts import macro_jump_scores as s


class MarketJumpTests(unittest.TestCase):
    @staticmethod
    def inputs():
        rng=np.random.default_rng(3)
        n=100
        d=pd.DataFrame(dict(prior5=rng.uniform(.10,.45,n),gap=rng.normal(size=n),
                            actual=rng.uniform(.05,.60,n)))
        d["event"]=d.actual.sub(d.prior5).ge(m.LEVEL)
        d["excess"]=(d.actual-d.prior5-m.LEVEL).clip(lower=0.)
        return d.iloc[:75].copy(),d.iloc[75:].copy()

    def test_historical_match(self):
        a,b=self.inputs()
        cols=["prior5","gap"]
        q=m.predict(a,b[cols],cols,.03)
        binary,emp=m.old.forecast(a,b,cols)
        np.testing.assert_allclose(q["prob"],.5*(binary+emp))
        np.testing.assert_allclose(q["tail"],q["prob"]*q["size"])
        self.assertTrue((q["tail"]>=0.).all() and (q["prob"]<=1.).all())

    def test_unavailable_outcomes(self):
        a,b=self.inputs()
        cols=["prior5","gap"]
        before=m.predict(a,b,cols,.05)
        b["actual"]=999.
        b["event"]=~b.event
        b["excess"]=np.nan
        after=m.predict(a,b,cols,.05)
        for name in before:
            np.testing.assert_array_equal(before[name],after[name])

    def test_future_feature_cannot_influence_today(self):
        a,b=self.inputs()
        cols=["prior5","gap"]
        before=m.predict(a,b,cols,.05)
        b.loc[b.index[-1],"gap"]=1e12
        after=m.predict(a,b,cols,.05)
        for name in before:
            np.testing.assert_allclose(before[name][:-1],after[name][:-1],atol=1e-13)

    def test_no_past_jumps(self):
        a,b=self.inputs()
        a["event"]=False
        a["actual"]=a.prior5
        a["excess"]=0.
        q=m.predict(a,b,["prior5","gap"],.07)
        np.testing.assert_allclose(q["size"],.07)
        np.testing.assert_allclose(q["tail"],q["constant"])
        np.testing.assert_allclose(q["direct"],0.)

    def test_severity_shrinkage(self):
        x=np.ones((25,2))
        hit=np.zeros(25,dtype=bool)
        hit[0]=True
        e=.12*hit
        cap=np.array([1.,.03,0.])
        size,center=m.severity(x,x[:3],hit,e,.05,cap)
        self.assertAlmostEqual(center,(.12+10*.05)/11)
        np.testing.assert_allclose(size,[center,.03,0.])

    def test_jump_threshold(self):
        d=pd.DataFrame(dict(event=[True,False],prob_base=[.75,.10]))
        pred,err=s.measures(d,"prob")
        self.assertEqual(list(pred),["base"])
        np.testing.assert_allclose(err.base,[-.25,.1])


if __name__=="__main__":
    unittest.main()
