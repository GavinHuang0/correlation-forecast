import unittest

import numpy as np
import pandas as pd

from scripts.sector_selection_inference import comparisons


class SectorSelectionInferenceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "portfolio": {"annualization": 252},
            "inference": {"block_sessions": [2, 3], "seed": 1729, "resamples": 200},
        }
        variants = ["all", "top2", "random2", "shuffled2", "cash", "random_cash",
                    "top1", "random1", "top3", "random3"]
        rows = []
        for fold, month, n in [("early", 1, 7), ("late", 7, 5)]:
            for j, date in enumerate(pd.bdate_range(pd.Timestamp(2025, month, 2), periods=n)):
                for model in "AB":
                    for name in variants:
                        # Shared daily moves cancel only under paired resampling.
                        edge = ((j + 1) if fold == "early" else -(j + 1)) * 1e-5
                        chosen = name == "top2"
                        idle = name in ("cash", "random_cash")
                        net = (j % 3) * .003 + (model == "B") * .0001 + chosen * edge
                        rows.append({
                            "model": model, "variant": name, "fold": fold, "trade_date": date,
                            "net_return": 0. if idle else net,
                            "gross_exposure": 0. if idle else .5 + chosen * .01 * (-1)**j,
                        })
        self.full = pd.DataFrame(rows)
        self.basic = self.full[~self.full.variant.str.endswith(("1", "3"))]

    def test_optional_controls_and_pair_coverage(self):
        for frame, per_block, counts in [(self.basic, 34, [2]), (self.full, 58, [1, 2, 3])]:
            result = comparisons(frame, self.cfg)
            pairs = result.set_index(["candidate", "base", "block_sessions"])
            self.assertTrue(pairs.index.is_unique)
            self.assertEqual(len(pairs), 2 * per_block)
            for name in frame.variant.unique():
                row = pairs.loc[(f"B_{name}", f"A_{name}", 2)]
                self.assertAlmostEqual(row.estimate, 0. if "cash" in name else .0252)
                for model in "AB":
                    self.assertIn((f"{model}_{name}", "zero", 3), pairs.index)
            for model in "AB":
                for k in counts:
                    self.assertIn((f"{model}_top{k}", f"{model}_all", 2), pairs.index)
                    self.assertIn((f"{model}_top{k}", f"{model}_random{k}", 2), pairs.index)
                    self.assertIn((f"{model}_random{k}", f"{model}_all", 2), pairs.index)
                self.assertIn((f"{model}_top2", f"{model}_shuffled2", 2), pairs.index)
                self.assertIn((f"{model}_shuffled2", f"{model}_all", 2), pairs.index)
                for base in ["top2", "all", "random_cash"]:
                    self.assertIn((f"{model}_cash", f"{model}_{base}", 2), pairs.index)

    def test_exploratory_top_three_control(self):
        shuffled = self.full[self.full.variant.eq("random3")].assign(variant="shuffled3")
        result = comparisons(pd.concat([self.full, shuffled], ignore_index=True), self.cfg)
        check = result[result.candidate.eq("B_top3") & result.base.eq("B_shuffled3")]
        self.assertEqual(len(check), 2)
        np.testing.assert_allclose(check.estimate, 0.)

    def test_fold_contained_draws_costed_net_and_exposures(self):
        result = comparisons(self.basic.sample(frac=1, random_state=4), self.cfg)
        row = result.query("candidate=='A_top2' and base=='A_random2' and block_sessions==3").iloc[0]
        self.assertAlmostEqual(row.estimate, 252 * (28 - 15) * 1e-5 / 12)
        self.assertEqual((row.folds_improved, row.folds_total), (1, 2))
        self.assertAlmostEqual(row.mean_gross_gap, .02 / 12)
        self.assertAlmostEqual(row.mean_abs_gross_gap, .01)
        rng = np.random.default_rng([1729, 3])
        draws = np.zeros(200)
        for n, sign in [(7, 1), (5, -1)]:
            starts = rng.integers(0, n - 2, size=(200, (n + 2) // 3))
            indexes = (starts[:, :, None] + np.arange(3)).reshape(200, -1)[:, :n]
            draws += sign * (indexes + 1).sum(axis=1) * 1e-5
        expected = np.quantile(draws * 252 / 12, [.025, .975])
        np.testing.assert_allclose([row.ci_low, row.ci_high], expected, rtol=0, atol=1e-14)

    def test_reject_unmatched_dates_or_incomplete_controls(self):
        for frame, message in [
            (self.basic.iloc[1:], "Unmatched"),
            (self.full[self.full.variant.ne("random1")], "Unmatched"),
            (pd.concat([self.basic, self.basic.iloc[:1]]), "Duplicate"),
            (self.basic.assign(net_return=np.nan), "Nonfinite"),
            (self.basic.assign(gross_exposure=np.inf), "Nonfinite"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                comparisons(frame, self.cfg)


if __name__ == "__main__":
    unittest.main()
