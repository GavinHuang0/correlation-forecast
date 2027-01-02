"""Check coefficient sharing, prior-only transforms, split boundaries and protection."""
import unittest

import numpy as np
import pandas as pd

from scripts import industry_slopes as s


def fixture():
    rng = np.random.default_rng(8)
    day = np.repeat(pd.date_range("2024-12-28",periods=7),4)
    d = pd.DataFrame(dict(forecast_date=day,end_date=day,target="t1_loo",session=np.repeat(np.arange(7),4),
                          jump_event=0,fold=np.where(day.year==2024,"fold_10","fold_11"),
                          sector=["a","a","b","b"]*7,stock=["a1","a2","b1","b2"]*7,
                          extended=False,current=rng.normal(size=28),actual_fisher_z=rng.normal(size=28)))
    d["actual_correlation"] = np.tanh(d.actual_fisher_z)
    d.loc[[0,18],"extended"] = True
    for name in s.FEATURES[1:]:
        d[name] = rng.normal(size=len(d))
    return d


class IndustrySlopeTests(unittest.TestCase):
    def test_weighted_intercept_solution(self):
        xy = [(np.ones((2,1)),np.ones(2)*4),(np.ones((6,1)),np.zeros(6))]
        result = s.coefficients(xy)
        np.testing.assert_allclose(result["separate"].ravel(),[2.,0.])
        np.testing.assert_allclose(result["pooled"].ravel(),[.5,.5])
        np.testing.assert_allclose(result["partial"].ravel(),[1.25,.25])

    def test_sharing_limits(self):
        rng = np.random.default_rng(6)
        xy = [(rng.normal(size=(n,4)),rng.normal(size=n)) for n in (6,9,11)]
        zero = s.coefficients(xy,penalty=0)
        large = s.coefficients(xy,penalty=1e6)
        np.testing.assert_allclose(zero["partial"],zero["separate"],atol=1e-12)
        np.testing.assert_allclose(large["partial"],large["pooled"],atol=1e-5)
        with self.assertRaises(ValueError):
            s.coefficients(xy,penalty=-1.)

    def test_no_cross_industry_labels_in_separate(self):
        d = fixture()
        result = s.fit_fold(d,"fold_11")[0]
        d.loc[d.sector.eq("a"),"actual_fisher_z"] += 3.
        other = s.fit_fold(d,"fold_11")[0]
        b = result.sector.eq("b") & ~result.extended
        np.testing.assert_array_equal(result.separate[b],other.separate[b])
        for arm in ("pooled","partial"):
            self.assertFalse(np.allclose(result.loc[b,arm],other.loc[b,arm]))

    def test_protection_and_no_test_label_use(self):
        d = fixture()
        result = s.fit_fold(d,"fold_11")[0]
        for arm in s.ARMS:
            np.testing.assert_array_equal(result[arm][result.extended],result.current[result.extended])
        d.loc[d.extended | d.fold.eq("fold_11"),"actual_fisher_z"] += 30.
        d.loc[0,"current"] += 40.
        alt = s.fit_fold(d,"fold_11")[0]
        np.testing.assert_array_equal(result[list(s.ARMS)],alt[list(s.ARMS)])

    def test_excludes_future_observations_from_scaling(self):
        d = fixture()
        before = s.fit_fold(d,"fold_11")[0]
        d.loc[27,["current","vix","z5"]] = 150.
        after = s.fit_fold(d,"fold_11")[0]
        self.assertFalse(np.allclose(before.loc[27,list(s.ARMS)].to_numpy(float),
                                     after.loc[27,list(s.ARMS)].to_numpy(float)))
        np.testing.assert_array_equal(before[list(s.ARMS)].iloc[:-1],after[list(s.ARMS)].iloc[:-1])

    def test_overlapping_outcomes_rejected(self):
        d = fixture()
        d.loc[10,"end_date"] = pd.Timestamp("2025-01-01")
        with self.assertRaisesRegex(ValueError,"incomplete outcomes"):
            s.fit_fold(d,"fold_11")


if __name__=="__main__":
    unittest.main()
