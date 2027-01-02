"""Validate public results and the cross-study matching rules without private files."""

import unittest
import json

import numpy as np
import pandas as pd

from scripts import forecast_review_checks as review


class ReviewChecks(unittest.TestCase):
    def test_mismatched_labels_keys_and_duplicates_are_rejected(self):
        a = pd.DataFrame(dict(fold=["f"], target="t1_etf", forecast_date="2024-01-03",
                              sector="S", stock="A", actual_fisher_z=.2, actual_correlation=.197,
                              base=.1))
        merged = review.aligned(a, a, {"base": "other"})
        self.assertEqual(merged.base.item(), merged.other.item())
        for mismatch in (a.assign(actual_fisher_z=0.), a.assign(stock="B"), pd.concat([a, a])):
            with self.assertRaises(ValueError):
                review.aligned(a, mismatch, {"base": "other"})

    def test_archived_c6_gain_and_identity_control(self):
        results = pd.read_csv(review.REPORT / "c6/comparisons.csv")
        xgb = results.query("anchor == 'xgb' and candidate == 'c6'").set_index("reference")
        self.assertAlmostEqual(xgb.loc["base", "gain"], .01384372, places=7)
        self.assertLess(abs(xgb.loc["wrong_stock", "gain"]), 1e-12)
        self.assertLess(xgb.loc["ensemble", "lower"], 0.)
        self.assertGreater(xgb.loc["ensemble", "upper"], 0.)

    def test_block_checks_reproduce_point_losses_across_runs(self):
        checks = pd.read_csv(review.REPORT / "sensitivity.csv")
        self.assertEqual(set(checks.block), {5, 10, 20, 40})
        scores = pd.read_csv(review.REPORT / "reports/scores.csv")
        ref = scores.query("sample == 'full' and reference == 'base'").rename(
            columns={"correction": "model"}
        )
        compared = checks.query("reference == 'base' and model in ['reports', 'joint', 'stock_reports']")
        m = compared.merge(ref, on=["target", "model"], validate="many_to_one")
        self.assertEqual(len(m), 4 * 4 * 3)
        np.testing.assert_allclose(m.gain_pct, m.mse_gain_pct, atol=1e-7, rtol=0)
        self.assertTrue(m.dates.isin([605, 625]).all())
        self.assertTrue(m.rows.eq(m.dates * 30).all())

    def test_article_metrics_match_across_comparisons(self):
        raw = pd.read_csv(review.REPORT / "qwen/benchmark.csv").query("split == 'evaluation'")
        post = pd.read_csv(review.REPORT / "qwen/followup.csv")
        for frame in (raw, post):
            self.assertTrue(frame.query("field == 'group'").n.eq(158).all())
            self.assertTrue(frame.query("field == 'mean'").n.eq(228).all())
            for _, model in frame.groupby("model"):
                if "mean" in set(model.field):
                    value = model.query("field == 'mean'").macro_f1.item()
                    self.assertAlmostEqual(value, model.query("field not in ['group', 'mean']").macro_f1.mean())
        keys = ["model", "field", "macro_f1", "accuracy", "n"]
        self.assertEqual(len(raw.merge(post, on=keys)), 16)

    def test_pilot_loss_ratios_and_complete_ledger(self):
        folder = review.REPORT / "qwen"
        ledger = json.loads((folder / "pilot.json").read_text("utf8"))
        for model in ("qwen", "flan"):
            stats = ledger["article_scores"][model]
            self.assertEqual(stats["n"], 8001)
            self.assertEqual(sum(stats["top_choice_counts"]), stats["n"])
        pilot = pd.read_csv(folder / "pilot.csv")
        self.assertEqual(pilot.target.nunique(), 4)
        self.assertTrue(pilot.n.eq(pilot.dates * 30).all())
        np.testing.assert_allclose(100 * (1 - (pilot.z_rmse / pilot.base_z_rmse)**2),
                                   pilot.gain_pct, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
