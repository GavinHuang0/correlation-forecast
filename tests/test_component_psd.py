"""Matrix representation and chronological validation checks."""
import unittest

import numpy as np
import pandas as pd

from scripts import component_psd as psd


class TestPSD(unittest.TestCase):
    def test_symmetric_log_roundtrip_preserves_sign_and_scale(self):
        entries = np.array([[.2, -.1, .4], [.5, 0., .5], [.3, .45, 1.2]])
        log = psd.symmetric_map(entries, np.log)
        recovered = psd.symmetric_map(log, np.exp)
        np.testing.assert_allclose(recovered, entries, atol=1e-14)
        rho, eig = psd.recover(log)
        np.testing.assert_allclose(rho, entries[:, 1]/np.sqrt(entries[:, 0]*entries[:, 2]))
        scaled_rho, scaled_eig = psd.recover(psd.symmetric_map(entries*1e-6, np.log))
        np.testing.assert_allclose(scaled_rho, rho, atol=1e-14)
        np.testing.assert_allclose(scaled_eig, eig*1e-6)
        self.assertTrue((eig > 0).all())

    def test_rejects_nonpositive_matrix(self):
        for cov in (1., 2., -1., -2., np.nan):
            with self.assertRaises(ValueError):
                psd.symmetric_map(np.array([[1., cov, 1.]]), np.log)

    def test_exponential_makes_indefinite_log_prediction_positive(self):
        entries = np.array([[-5., 1.2, -4.], [1., -3., -1.], [0., 0., 0.]])
        rho, eig = psd.recover(entries)
        self.assertTrue((eig > 0).all())
        self.assertTrue((np.abs(rho) < 1).all())
        np.testing.assert_allclose(np.sign(rho), [1., -1., 0.])

    def test_test_outcomes_cannot_affect_forecast_or_lambda(self):
        random = np.random.default_rng(8)
        x = pd.DataFrame(random.normal(size=(100, 4)))
        x.iloc[10, 1] = np.nan
        y = random.normal(size=(100, 4))
        train, valid, test = np.split(np.arange(100), [55, 80])
        result, stats = psd.fit_fold(x, y, train, valid, test)
        y[test] = 100.
        revised, revised_stats = psd.fit_fold(x, y, train, valid, test)
        np.testing.assert_array_equal(result, revised)
        self.assertEqual(stats, revised_stats)

    def test_test_input_cannot_change_another_test_prediction(self):
        random = np.random.default_rng(9)
        x = pd.DataFrame(random.normal(size=(100, 4)))
        y = random.normal(size=(100, 4))
        train, valid, test = np.split(np.arange(100), [55, 80])
        result, _ = psd.fit_fold(x, y, train, valid, test)
        x.iloc[-1] = 2.
        revised, _ = psd.fit_fold(x, y, train, valid, test)
        np.testing.assert_allclose(result[:-1], revised[:-1], rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
