"""Temporal and numerical checks for the daily residual experiments."""
import unittest

import numpy as np
import pandas as pd

from scripts import residual_updates as study


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.days = np.arange(100)
        self.sector = np.repeat(np.arange(2), 3)
        self.error = np.random.default_rng(179).standard_normal((100, 6))
        self.ok = np.ones((100, 6), dtype=bool)

    def test_shrunken_levels_and_empty_groups(self):
        result = study.levels(np.array([4., 0., 0., 0., 0., 0.]),
                              np.array([1., 0., 1., 0., 0., 0.]), self.sector)
        np.testing.assert_allclose(result[0], .7)
        np.testing.assert_allclose(result[1], .7)
        np.testing.assert_allclose(result[2], [1., .7, .4, .7, .7, .7])
        result = study.levels(np.array([3., 3., 3., -1., -1., -1.]), np.ones(6), self.sector)
        np.testing.assert_allclose(result[0], .35)
        np.testing.assert_allclose(result[1], [.85]*3+[-.15]*3)

    def test_same_session_and_immature_outcomes_are_inaccessible(self):
        for fn in [study.corrections, study.reversal]:
            for extra in [0, study.DELAY]:
                cut = 97
                changed = self.error.copy()
                changed[self.days+4 >= cut-extra] += 200.
                inputs = self.days, self.days+4
                original, _ = fn(*inputs, self.error, self.ok, self.sector, delay=extra)
                after, _ = fn(*inputs, changed, self.ok, self.sector, delay=extra)
                np.testing.assert_array_equal(original[:, :cut+1], after[:, :cut+1])
                self.assertTrue((original[:, cut+1] != after[:, cut+1]).any())
                self.assertFalse(original[:, :study.BURN+extra+4].any())

    def test_ewma_is_normalized_and_excludes_guarded_training_rows(self):
        ok = self.ok.copy()
        ok[1, :] = False
        err = np.ones_like(self.error)
        err[0] = 6.
        err[1] = 123.
        out, count = study.corrections(self.days, self.days, err, ok, self.sector, half_life=2, burn=1)
        self.assertFalse(out[:, 1].any())
        self.assertEqual(count[3], 3)
        np.testing.assert_allclose(out[:, 3], .35*(6*.5+1)/1.5)

    def test_reversal_direction_and_full_prior_cross_section(self):
        error = self.error.copy()
        error[70] = [-6., -2., -1., 0., 0., 3.]
        ok = self.ok.copy()
        ok[70, :] = False
        ok[75, 1] = False
        (both, local), valid = study.reversal(self.days, self.days+4, error, ok, self.sector)
        self.assertTrue(valid[75])
        # Prior mean signed bias is +1, so subtract .1 from the local adjustment.
        np.testing.assert_allclose(both[75], [.4, 0., -.1, -.2, -.2, -.5])
        np.testing.assert_allclose(local[75], [.5, 0., 0., -.1, -.1, -.4])

    def test_reversal_never_carries_back_across_missing_sessions(self):
        use = (self.days < 71) | (self.days > 74)
        days = self.days[use]
        values, live = study.reversal(days, days+4, self.error[use], self.ok[use], self.sector)
        np.testing.assert_array_equal(days[~live & (days >= 75)], [76,77,78,79])
        self.assertFalse(values[:, ~live].any())

    def test_panel_order_and_earnings_invariant(self):
        dates = pd.bdate_range("2024-01-02", periods=100)
        frame = pd.DataFrame(dict(fold="fold_09", target="t1_etf", stock=np.tile(np.arange(30),100),
                                  sector=np.tile(np.repeat(np.arange(5),6),100),
                                  extended=np.arange(3000)%11 == 0, forecast_date=dates.repeat(30),
                                  end_date=dates.repeat(30), actual_fisher_z=.35, extended_recent126=.15))
        pred, history = study.estimates(frame, "t1_etf", dates)
        self.assertEqual(list(pred.columns), [*study.INDEX,"baseline",*study.METHODS])
        np.testing.assert_array_equal(pred.loc[frame.extended, study.METHODS], .15)
        self.assertAlmostEqual(pred.iloc[-1].upd_hier, .15 + .35*.2)
        self.assertEqual(history.latest.iloc[-1], dates[-2])
        self.assertEqual(history.delayed_latest.iloc[-1], dates[-22])
        frame.loc[[42,43], "stock"] = [13,12]
        with self.assertRaisesRegex(ValueError, "ordering"):
            study.estimates(frame, "t1_etf", dates)


if __name__ == "__main__":
    unittest.main()
