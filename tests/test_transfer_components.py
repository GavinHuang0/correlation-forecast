"""Component forecast feasibility and maturity tests."""
import unittest
import numpy as np
import pandas as pd
from scripts import forecast_components as c


class Components(unittest.TestCase):
    def test_signed_reconstruction_and_past_only_normalization(self):
        moments = pd.DataFrame(dict(cov=[-.3,.6,.8], var=[4.,1.,2.], ref=[1.,2.,2.]))
        bases = pd.DataFrame(dict(var=[4.,2.,np.nan], ref=[2.,3.,np.nan]))
        norm, logged, scale = c.encode(moments, bases, [0,1])
        np.testing.assert_allclose(scale[-1,1:], [3.,2.5])
        m, rho, bad, z = c.decode(logged)
        np.testing.assert_allclose(rho, [-.15,.6/np.sqrt(2.),.4])
        np.testing.assert_allclose(np.tanh(z),rho)
        np.testing.assert_allclose(m*scale,moments)
        self.assertFalse(bad.any())
        np.testing.assert_allclose(c.decode(norm,arithmetic=True)[-1],z)

    def test_infeasible_predictions_are_measured_before_clipping(self):
        _, rho, bad, z = c.decode(np.array([[2.,1.,1.],[-1.,-.1,1.]]), arithmetic=True)
        np.testing.assert_array_equal(bad,[False,True])
        self.assertGreater(rho[0],1.)
        np.testing.assert_allclose(np.tanh(z),[.995,-.995])

    def test_ridge_ignores_test_labels(self):
        x = pd.DataFrame({"a": [1.,2.,4.,np.nan,200.]})
        y = np.arange(10, dtype=float).reshape(5,2)
        before = c.ridge(x,y,[0,1,2],[3,4])
        y[3:,:] = 1e6
        np.testing.assert_allclose(before,c.ridge(x,y,[0,1,2],[3,4]))
