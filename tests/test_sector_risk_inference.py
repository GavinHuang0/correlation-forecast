import unittest

import numpy as np
import pandas as pd

from scripts.sector_risk_inference import comparisons


class RiskInferenceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"portfolio": {"annualization": 252},
                    "inference": {"block_sessions": [2, 3], "seed": 1729, "resamples": 200}}
        self.variants = ["net", "test", "all", "random3"]
        frame = pd.DataFrame({
            "fold": ["first"] * 6 + ["second"] * 7,
            "trade_date": pd.bdate_range("2020-01-02", periods=13),
            "gross_exposure": .4,
        })
        raw = (np.arange(13) % 5 - 2) * .001
        delta = np.where(frame.fold.eq("first"), .0003, -.0001)
        self.returns = np.column_stack([raw, raw + delta])
        self.daily = pd.concat([
            frame.assign(model=m, variant=v, net_return=self.returns[:, int(v == "test")])
            for m in "AB" for v in self.variants
        ], ignore_index=True)

    def test_intervals_match_explicit_fold_contained_sampling(self):
        rows = comparisons(self.daily.sample(frac=1, random_state=7), self.cfg, self.variants)
        pairs = rows[rows.block_sessions.eq(3)].set_index(["candidate", "base"])
        row = pairs.loc[("A_test", "A_net")]
        self.assertEqual((row.folds_improved, row.folds_total, row.sharpe_resamples), (1, 2, 200))
        rng = np.random.default_rng([1729, 3])
        sample = []
        for start, n in [(0, 6), (6, 7)]:
            first = rng.integers(0, n - 2, (200, (n + 2) // 3))
            indices = (first[:, :, None] + np.arange(3)).reshape(200, -1)[:, :n]
            sample.append(self.returns[start + indices])
        draws = np.concatenate(sample, axis=1)
        means = draws.mean(axis=1)
        ratios = means * np.sqrt(252) / draws.std(axis=1, ddof=1)
        actual = self.returns.mean(axis=0) * np.sqrt(252) / self.returns.std(axis=0, ddof=1)
        self.assertAlmostEqual(row.sharpe_estimate, actual[1] - actual[0])
        np.testing.assert_allclose([row.ci_low, row.ci_high],
                                   np.quantile((means[:, 1] - means[:, 0]) * 252, [.025, .975]))
        np.testing.assert_allclose([row.sharpe_ci_low, row.sharpe_ci_high],
                                   np.quantile(ratios[:, 1] - ratios[:, 0], [.025, .975]))
        zero = pairs.loc[("A_test", "zero")]
        self.assertAlmostEqual(zero.sharpe_estimate, actual[1])
        np.testing.assert_allclose([zero.sharpe_ci_low, zero.sharpe_ci_high],
                                   np.quantile(ratios[:, 1], [.025, .975]))

    def test_pair_coverage_and_no_sharpe_for_average_random_paths(self):
        rows = comparisons(self.daily, self.cfg, self.variants)
        pairs = rows[rows.block_sessions.eq(2)].set_index(["candidate", "base"])
        self.assertEqual(len({frozenset(pair) for pair in pairs.index}), len(pairs))
        for v in self.variants:
            self.assertIn((f"B_{v}", f"A_{v}"), pairs.index)
            for m in "AB":
                self.assertIn((f"{m}_{v}", "zero"), pairs.index)
                if v != "test":
                    self.assertIn((f"{m}_test", f"{m}_{v}"), pairs.index)
        random = rows.candidate.str.endswith("_random3") | rows.base.str.endswith("_random3")
        self.assertTrue(rows.sharpe_estimate.isna().eq(random).all())
        self.assertTrue(rows.sharpe_resamples.eq(0).eq(random).all())

    def test_shuffled_timing_control(self):
        combined = self.daily[self.daily.variant.eq("test")].assign(variant="combined")
        shuffled = combined.assign(variant="shuffled3")
        rows = comparisons(pd.concat([self.daily, combined, shuffled]), self.cfg,
                           self.variants + ["combined", "shuffled3"])
        timing = rows[rows.candidate.str.endswith("_shuffled3") | rows.base.str.endswith("_shuffled3")]
        self.assertEqual(len(timing), 10)
        self.assertTrue(timing.sharpe_estimate.isna().all())
        self.assertTrue(timing.sharpe_resamples.eq(0).all())
        for m in "AB":
            self.assertEqual(len(timing[timing.candidate.eq(f"{m}_combined")
                                        & timing.base.eq(f"{m}_shuffled3")]), 2)

    def test_zero_volatility_custom_base_and_bad_inputs(self):
        frame = self.daily[self.daily.variant.isin(["test", "net"])].copy()
        frame.loc[frame.variant.eq("test"), "net_return"] = .001
        variants = ["test", "net"]
        rows = comparisons(frame, self.cfg, variants, base="test")
        flat = rows[rows.base.eq("A_test") & rows.candidate.eq("A_net")]
        self.assertEqual(len(flat), 2)
        self.assertTrue(flat.sharpe_ci_high.isna().all())
        self.assertTrue(flat.sharpe_estimate.isna().all())
        self.assertTrue(flat.estimate.notna().all())
        for invalid in [frame.iloc[1:], frame.assign(net_return=np.nan),
                        pd.concat([frame, frame.iloc[:1]])]:
            with self.assertRaises(ValueError):
                comparisons(invalid, self.cfg, variants)
        with self.assertRaises(ValueError):
            comparisons(frame, self.cfg, variants + ["test"])


if __name__ == "__main__":
    unittest.main()
