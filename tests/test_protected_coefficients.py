"""Constrained calibration and attribution checks."""
import unittest

import numpy as np

from scripts import protected_coefficients as pc


class TestProtectedCoefficients(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(942)
        self.x = rng.normal(size=(9, 30, 5))
        self.y = rng.normal(size=(9, 30))
        xt = self.x.transpose(0, 2, 1)
        self.xx = xt @ self.x
        self.xy = (xt @ self.y[:, :, None])[:, :, 0]
        self.weights = rng.uniform(0.1, 1.0, size=(4, len(self.x)))
        self.lock = np.array([True, False, False, True, False])
        self.base = np.linalg.lstsq(self.x.reshape(-1, 5), self.y.ravel(), rcond=None)[0]

    def test_locked_terms_and_unrecognized_design(self):
        for horizon, post in ((1, "notices2"), (5, "notices1")):
            cols = ["sector_Test", post, "stock_A", "observed_or_announced", "fallback13",
                    "fallback52", "constant", "peer_count"]
            np.testing.assert_array_equal(pc.protected_mask(cols, horizon),
                                          [False, True, False, True, True, True, False, True])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                pc.protected_mask(cols[:-1], horizon)
            with self.assertRaisesRegex(ValueError, "Unclassified"):
                pc.protected_mask(cols + ["unregistered"], horizon)

    def test_matches_explicit_constrained_weighted_regression(self):
        beta = pc.constrained_fit(self.xx, self.xy, self.weights, self.base, self.lock)
        corrected = self.y - self.x[:, :, self.lock] @ self.base[self.lock]
        for w, row in zip(self.weights, beta):
            np.testing.assert_array_equal(row[self.lock], self.base[self.lock])
            s = np.sqrt(w)[:, None]
            expected = np.linalg.lstsq((self.x[:, :, ~self.lock] * s[:, :, None]).reshape(-1, 3),
                                       (corrected * s).ravel(), rcond=None)[0]
            np.testing.assert_allclose(row[~self.lock], expected, atol=1e-13)

    def test_equal_weights_recover_original_levels(self):
        result = pc.constrained_fit(self.xx, self.xy, np.ones((1, 9)), self.base, self.lock)
        np.testing.assert_allclose(result[0], self.base, atol=1e-13)
        for invalid in (np.ones(5, dtype=bool), np.zeros(5, dtype=bool), np.ones(3, dtype=bool)):
            with self.assertRaisesRegex(ValueError, "mask"):
                pc.constrained_fit(self.xx, self.xy, self.weights, self.base, invalid)

    def test_decomposition_adds_to_forecast_loss_difference(self):
        beta = pc.constrained_fit(self.xx, self.xy, self.weights, self.base, self.lock)
        delta = beta - self.base
        x = self.x[:len(beta)]
        names = ["first", "stock_A", "stock_B", "second", "constant"]
        frozen = (x @ self.base).ravel()
        adaptive = np.einsum("ijk,ik->ij", x, beta).ravel()
        truth = self.y[:len(beta)].ravel()
        result = pc.decompose(x, delta, self.lock, names, frozen, adaptive, truth)
        np.testing.assert_array_equal(result[["first", "second"]], 0.)
        np.testing.assert_allclose(result.levels, (adaptive - truth)**2 - (frozen - truth)**2, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
