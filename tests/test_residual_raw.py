"""Checks for protected raw output and previous-half eligibility."""
import unittest

import numpy as np
import pandas as pd

from scripts import residual_raw as study


class TestResidualRaw(unittest.TestCase):
    def test_exact_empirical_integration_and_protection(self):
        z = np.array([.2, .4, 1.2])
        error = np.array([-.2, .4, .05])
        p = study.raw_candidates(z, error, .5, [True, False, False])
        for pred in p.values():
            self.assertEqual(pred[0], np.tanh(z[0]))
        np.testing.assert_allclose(p["smear"][1:], [np.tanh(error+a).mean() for a in z[1:]])
        r = np.tanh(z[1])
        self.assertAlmostEqual(p["curvature"][1], r-r*(1-r*r)*np.mean(error**2))
        self.assertEqual(p["offset"][2], 1.)

    def panel(self):
        dates = pd.date_range("2024-01-02", periods=5, freq="180D")
        return pd.DataFrame(dict(fold=np.repeat(study.study.cal.TEST,2), forecast_date=dates.repeat(2),
                                 stock=["A","B"]*5, sector="group", target="t1_loo",
                                 end_date=dates.repeat(2), baseline=.4, actual_fisher_z=.2,
                                 actual_correlation=np.tanh(.2), extended=[False,True]*5))

    def test_current_half_and_protected_history_do_not_enter(self):
        p = self.panel()
        before, _ = study.predict(p)
        p.loc[1:, ["actual_fisher_z", "actual_correlation"]] = -.7
        after, audit = study.predict(p)
        np.testing.assert_array_equal(before[list(study.MODELS)].iloc[:2], after[list(study.MODELS)].iloc[:2])
        np.testing.assert_array_equal(after.baseline, .4)
        self.assertEqual([row["train"] for row in audit], [1,2,3,4])
        self.assertNotEqual(before.smear.iloc[2], after.smear.iloc[2])

    def test_missing_or_immature_training_rejected(self):
        p = self.panel()
        p.loc[0, "end_date"] = p.forecast_date.iloc[2]
        with self.assertRaisesRegex(ValueError, "Immature"):
            study.predict(p)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            study.predict(p.iloc[2:])
