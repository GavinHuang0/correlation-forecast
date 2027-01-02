"""Paired width comparisons, losses across rotations and frozen controls."""
import unittest

import numpy as np
import pandas as pd

from scripts import expansion_evidence as ev


def fixture():
    # Exact production date counts permit testing the scorecard guards without price files.
    dates = pd.bdate_range("2024-07-01", periods=501)
    folds = np.repeat(ev.ind.WINDOWS, [128, 122, 128, 123])
    stocks = pd.DataFrame(dict(stock=[f"S{i:02}" for i in range(30)], sector=np.repeat(list("ABCDE"), 6)))
    d = pd.DataFrame(dict(fold=folds, forecast_date=dates, session=np.arange(501))).merge(stocks, how="cross")
    d = d.assign(target="t1_etf", end_date=d.forecast_date, actual_fisher_z=0., actual_correlation=0.,
                 event=False, post=False, extended=d.session.eq(0), jump=d.session.eq(3))
    control, prior = d.copy(), d.copy()
    for m in ev.MODELS:
        for prefix in ("", "base_"):
            control[prefix+m+"_all"] = 1.
            for width, val in zip(ev.FITTED, (1., -1., 1., .5, .8), strict=True):
                d[prefix+m+"_"+width] = np.where(d.extended, 1., val)
    prior["pooled"] = 1.
    prior["raw_partial_local"] = .9
    prior["partial_local"] = np.where(d.extended, 1., .9)
    return d, prior, control


class ExpansionEvidenceTests(unittest.TestCase):
    def test_average_individual_losses_after_transform(self):
        d = ev.attach_references(*fixture(), "t1_etf")
        for scale in ("z", "rho"):
            loss, summary = ev.metrics(d, "final", scale)
            expected = np.tanh(1.)**2 if scale == "rho" else 1.
            np.testing.assert_allclose(loss.partial_8, expected)
            self.assertGreater(summary.set_index("model").loc["partial_8", "mae"], .7)
            self.assertLess(abs(summary.set_index("model").loc["partial_8", "bias"]), .01)

    def test_frozen_controls_and_earnings(self):
        d, prior, control = fixture()
        d.loc[0, "separate_10"] = .2
        with self.assertRaisesRegex(ValueError, "earnings"):
            ev.attach_references(d, prior, control, "t1_etf")
        d.loc[0, "separate_10"] = 1.
        control.loc[42, "pooled_all"] = .2
        with self.assertRaises(AssertionError):
            ev.attach_references(d, prior, control, "t1_etf")
        with self.assertRaisesRegex(ValueError, "sample"):
            ev.attach_references(d.iloc[1:], prior, control, "t1_etf")

    def test_paired_gain_and_wins(self):
        d = ev.attach_references(*fixture(), "t1_etf")
        # Use constant losses within every date irrespective of its flags.
        d = d.iloc[:30*25].copy()
        d["partial_10"] = .5
        loss, _ = ev.metrics(d, "final", "z")
        scores, parts = ev.evidence(d, loss)
        primary = scores[(scores.family == "width") & (scores.model == "partial_10")].iloc[0]
        np.testing.assert_allclose(primary[["gain","lo","hi","lo20","hi20","sim_lo","sim_hi"]]
                                   .to_numpy(float), 75.)
        self.assertEqual(primary.wins, 1)
        self.assertEqual(primary.stocks_better, 30)
        self.assertEqual(primary.sectors_better, 5)
        np.testing.assert_allclose(parts[parts.group == "all"].gain, scores.gain)

    def test_fixed_tuning_reference_and_intervals(self):
        d = ev.attach_references(*fixture(), "t1_etf").iloc[30:30*26].copy()
        loss, _ = ev.metrics(d, "base", "z")
        scores, _ = ev.evidence(d, loss)
        fixed = scores[scores.family.eq("fixed")]
        tuning = scores[scores.family.eq("tuning")]
        self.assertEqual(set(fixed.model), {m+"_10fixed" for m in ev.MODELS})
        self.assertEqual(set(tuning.reference), set(fixed.model))
        np.testing.assert_allclose(fixed.gain, 36.)
        np.testing.assert_allclose(tuning.gain, 100*(1-.5**2/.8**2))
        np.testing.assert_array_equal(scores.sim_lo.notna(), scores.family.eq("width"))
        self.assertEqual(scores.sim_hi.count(), 6)

    def test_omit_touched_windows(self):
        dates = pd.bdate_range("2025-03-31", periods=7)
        d = pd.DataFrame(dict(forecast_date=dates, end_date=dates+pd.offsets.BDay(4),
                              fold="fold_11", target="t2_loo", sector="X", stock="A",
                              session=range(7), extended=False, jump=False, event=False, post=False))
        masks = {(g, v): m for g, v, m in ev.segments(d)}
        np.testing.assert_array_equal(masks["omit","April7"], [1, 0, 0, 0, 0, 0, 1])
        self.assertFalse(masks["omit","2025H1"].any())


if __name__ == "__main__":
    unittest.main()
