"""Guards on timing, centering and separation of stock and market estimates."""
import unittest
import numpy as np
import pandas as pd

from scripts.shock_adjust import fit, GROUPS
from scripts.shock_blend import ramp, rules
from scripts.shock_checks import control_weights
from scripts.shock_reference import META, DATE, TARGETS
from scripts.jump_models import ridge, design


class ShockTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({"feature":np.r_[np.linspace(-2,2,23),50.,-4.,1.,2.,3.,4.,6.],
                                  "group":np.repeat(np.arange(10),3)})
        self.y = .2*self.data.feature-.01
        self.train = self.data.index<24
        self.test = ~self.train

    def test_prior_ridge_with_clipping(self):
        cols = ["feature"]
        z,_ = fit(self.data,self.train,self.test,self.y,cols)
        x,v = design(self.data[self.train],self.data[self.test],cols)
        np.testing.assert_allclose(z,ridge(x,self.y[self.train].to_numpy(),v,penalty=1.)[1],atol=1e-12)

    def test_test_values_do_not_train(self):
        data = self.data.copy()
        data.loc[[2,4,27],"feature"] = np.nan
        a,params = fit(data,self.train,self.test,self.y,["feature"])
        data.loc[29,"feature"] = -1e9
        b,more = fit(data,self.train,self.test,self.y.where(self.train,np.nan),["feature"])
        self.assertEqual(params,more)
        np.testing.assert_allclose(a[:-1],b[:-1],atol=0.)
        self.assertTrue(np.isfinite(a).all())

    def test_center_only_active_peers(self):
        mask = self.test & (self.data.index!=24) & (self.data.index!=25)
        y = self.y-self.y.groupby(self.data.group).transform("mean")
        pred,_ = fit(self.data,self.train,mask,y,["feature"],["group"])
        self.assertAlmostEqual(pred[0],0.)
        self.assertAlmostEqual(pred[1:].sum(),0.)

    def test_risk_rule(self):
        np.testing.assert_allclose(ramp(pd.Series([0,.7,.85,1.])),[0,0,.25,.5])
        for x in [1.1,np.nan,-.1]:
            with self.assertRaises(ValueError):
                ramp(pd.Series([x]))

    def test_stale_and_rolling_use_only_previous_weights(self):
        dates = pd.bdate_range(end="2024-07-10",periods=110)
        frame = pd.DataFrame({DATE:dates,"rank":np.linspace(0,1,len(dates))})
        a = control_weights(frame)
        frame.loc[dates>="2024-07-01","rank"] = .2
        b = control_weights(frame)
        self.assertAlmostEqual(a.lagged_mean.iat[0],b.lagged_mean.iat[0])
        np.testing.assert_allclose(a.stale,b.stale)
        self.assertNotAlmostEqual(a.equal_ex_post.iat[0],b.equal_ex_post.iat[0])

    def test_no_state_fields_as_models(self):
        for groups in [GROUPS]+[rules(t) for t in TARGETS]:
            arms = {arm for pairs in groups.values() for pair in pairs for arm in pair}
            self.assertFalse(set(META)&arms)
            self.assertTrue(all(a!=b for pairs in groups.values() for a,b in pairs))


if __name__=="__main__":
    unittest.main()
