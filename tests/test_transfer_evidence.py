"""Timing and comparison checks shared by the three sequential studies."""
import unittest
import numpy as np
import pandas as pd

from scripts import forecast_evidence as e, forecast_transfer as t


class TransferScoringTests(unittest.TestCase):
    def test_omit_half_scores_remaining_dates_against_matching_reference(self):
        p = pd.DataFrame(dict(forecast_date=pd.bdate_range("2024-01-02", periods=3),
                              fold=["fold_09","fold_09","fold_10"], target="t1_etf",
                              sector="x", event=False, day1=False, actual_fisher_z=0.,
                              model=[0.,1.,2.], ref=[1.,2.,1.]))
        out = e.breakdown(p, [("model","ref")], omit_halves=True)
        out = out[out.group.eq("omit_half")].set_index("value")
        self.assertAlmostEqual(out.loc["fold_10","gain"], 80.)
        self.assertAlmostEqual(out.loc["fold_10","saved_pp"], 400./6)
        self.assertAlmostEqual(out.loc["fold_09","gain"], -300.)
        self.assertEqual(out.loc["fold_09","dates"], 1)

    def test_simultaneous_ties_and_nonzero_alternative(self):
        p = np.array([0., 10.])
        lo, hi = e.simultaneous(p, np.array([[0., 5.], [0., 10.], [0., 15.]]))
        self.assertEqual((lo[0], hi[0]), (0., 0.))
        self.assertLess(lo[1], 10.)
        self.assertGreater(hi[1], 10.)

    def test_selector_excludes_current_results_and_checks_maturity(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="30D")
        p = pd.DataFrame(dict(fold=["a","b","c"], forecast_date=dates, target="t1_loo",
                              end_date=dates+pd.Timedelta(days=4), prior=1., candidate=0., actual_fisher_z=0.))
        r, _ = e.select_prior(p, ["prior","candidate"])
        p.loc[1:, "actual_fisher_z"] = 2.
        after, _ = e.select_prior(p, ["prior","candidate"])
        np.testing.assert_equal(r.selected.to_numpy(), [0., 0.])
        np.testing.assert_equal(after.selected.to_numpy(), [0., 1.])
        p.loc[0, "end_date"] = dates[1]
        with self.assertRaises(ValueError):
            e.select_prior(p, ["prior","candidate"])

    def test_raw_and_fisher_are_distinct(self):
        p = pd.DataFrame(dict(forecast_date=pd.bdate_range("2024-01-02", periods=30),
                              stock="x", sector="y", target="t2_etf", fold="A",
                              actual_fisher_z=0., actual_correlation=0., a=.5, b=1.))
        scores, _ = e.evaluate(p, {"contrast":[("a","b")]})
        self.assertAlmostEqual(scores.gain.iloc[0], 75.)
        self.assertLess(scores.gain.iloc[1], 75.)
        with self.assertRaises(ValueError):
            e.evaluate(pd.concat([p,p]), {"contrast":[("a","b")]})

    def test_fisher_only_touches_correlations(self):
        s = t.core.target_specs()[0]
        cols = list(t.rung.final_features(s)) + t.hist.rth_names("etf") + t.hist.overnight_names("etf")
        p = pd.DataFrame({col:[.8, np.nan] for col in cols})
        mats = t.matrices(p,s)
        raw, new = mats["orig"][0], mats["night"][0]
        for k in [s.core_features[0], "etf_o21", "etf_r126"]:
            self.assertAlmostEqual(new[k].iloc[0], np.arctanh(.8))
            self.assertTrue(np.isnan(new[k].iloc[1]))
        for k in ["vix_lag1","etf_stock_gap","etf_benchmark_gap"]:
            pd.testing.assert_series_equal(raw[k],new[k])
        self.assertEqual(len(mats["brief"][2]), 25)
