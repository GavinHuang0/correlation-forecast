import unittest
import numpy as np
import pandas as pd
from scripts import news5g_attribution as attribution, news5g_controls as controls


class DiagnosticTests(unittest.TestCase):
    def test_weighting_and_orthogonality(self):
        p = pd.DataFrame({"forecast_date":[1]*5+[2]*5,"sector":list("aabbb")*2,
                          "protected":[False,True,False,True,False,True,True,True,True,True]})
        changed = pd.DataFrame({"test":[1.,0.,2.,0.,3.,0.,0.,0.,0.,0.]})
        terms = attribution.split(p, changed)
        np.testing.assert_allclose(terms["market"].test, [2,0,2,0,2,0,0,0,0,0])
        np.testing.assert_allclose(terms["industry"].test, [-1,0,.5,0,.5,0,0,0,0,0])
        np.testing.assert_allclose(terms["stock"].test, [0,0,-.5,0,.5,0,0,0,0,0])
        np.testing.assert_allclose(sum(terms.values()), changed)
        np.testing.assert_allclose(sum((t**2).sum() for t in terms.values()), (changed**2).sum())
        with self.assertRaises(ValueError):
            attribution.split(p, changed+1)

    def test_all_past_and_wrong_stock_controls(self):
        keys = pd.MultiIndex.from_product([range(1,11),range(5),range(6)],
                    names=["forecast_date","sector","stock"]).to_frame(index=False)
        x = keys.to_numpy()
        trials = list(controls.variants(keys,x,draws=5))
        self.assertEqual(len(trials),11)
        for arm,i,y in trials:
            if arm=="wrong":
                np.testing.assert_array_equal(y[:,:2],x[:,:2])
                self.assertTrue((y[:,2]!=x[:,2]).all())
            elif arm=="shuffled":
                self.assertTrue((y[:,0]<x[:,0]).all())
                np.testing.assert_array_equal(y[30:,1:],x[30:,1:])
        wrong=np.stack([y[:,2] for k,i,y in trials if k=="wrong"])
        np.testing.assert_array_equal(np.sort(np.vstack([wrong,x[:,2]]),axis=0),
                                      np.broadcast_to(np.arange(6)[:,None],(6,len(x))))


if __name__=="__main__":
    unittest.main()
