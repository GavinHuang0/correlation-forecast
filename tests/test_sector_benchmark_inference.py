import unittest

import numpy as np
import pandas as pd

from scripts.sector_benchmark_inference import VARIANTS, comparisons


class SectorBenchmarkInferenceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "portfolio": {"annualization": 252},
            "inference": {"block_sessions": [10, 20], "resamples": 5000, "seed": 1729},
        }
        dates = pd.DataFrame({
            "fold": ["f1"] * 24 + ["f2"] * 28,
            "trade_date": pd.bdate_range("2025-01-02", periods=52),
        })
        i = np.arange(len(dates))
        shared = (i % 11 - 5) * .001
        self.gap = np.where(i < 24, i % 4, -(i % 3)) * .0001
        offsets = {"model": 0., "random": -.0002, "profit5": -1e-15}
        self.daily = pd.concat([
            dates.assign(model=m, variant=v,
                         net_return=shared + offsets.get(v, .0003) + (self.gap if m == "B" else 0.),
                         gross_exposure=.40 + ((-1.)**i * .01 if m == "B" else 0.))
            for m in "AB" for v in VARIANTS
        ], ignore_index=True)

    def test_contrast_coverage_and_schedule_flags(self):
        rows = comparisons(self.daily, self.cfg)
        self.assertEqual(len(rows), 60)
        self.assertFalse(rows.duplicated(["candidate", "base", "block_sessions"]).any())
        for _, table in rows.groupby("block_sessions"):
            for m in "AB":
                own = table[table.candidate.eq(m + "_model") & table.base.ne("A_model")]
                self.assertEqual(set(own.base), {"zero"} | {m + "_" + v for v in VARIANTS if v != "model"})
                self.assertFalse(own.same_schedule.any())
            paired = table[table.candidate.str.startswith("B_") & table.base.str.startswith("A_")]
            self.assertEqual(set(paired.candidate), {"B_" + v for v in VARIANTS})
            self.assertTrue(paired.candidate.str[2:].eq(paired.base.str[2:]).all())
            self.assertEqual(set(paired.loc[paired.same_schedule, "candidate"]),
                             {"B_momentum", "B_reversal", "B_momentum5", "B_reversal5", "B_random", "B_all"})

    def test_matches_explicit_nonwrapping_fold_draws_and_annualization(self):
        rows = comparisons(self.daily.sample(frac=1, random_state=17), self.cfg)
        for block in [10, 20]:
            table = rows[rows.block_sessions.eq(block)].set_index(["candidate", "base"])
            result = table.loc[("B_momentum", "A_momentum")]
            self.assertEqual((result.folds_improved, result.folds_total), (1, 2))
            self.assertAlmostEqual(result.mean_gross_gap, 0.)
            self.assertAlmostEqual(result.mean_abs_gross_gap, .01)
            rng = np.random.default_rng([1729, block])
            samples = np.zeros(5000)
            for fold in [self.gap[:24], self.gap[24:]]:
                n = len(fold)
                starts = rng.integers(0, n - block + 1, size=(5000, (n + block - 1) // block))
                idx = (starts[:, :, None] + np.arange(block)).reshape(5000, -1)[:, :n]
                samples += fold[idx].sum(axis=1)
            expected = np.r_[self.gap.sum(), np.quantile(samples, [.025, .975])]
            np.testing.assert_allclose([result.period_estimate, result.period_ci_low, result.period_ci_high],
                                       expected, atol=1e-14)
            np.testing.assert_allclose([result.estimate, result.ci_low, result.ci_high],
                                       expected * 252 / len(self.gap), atol=1e-14)
            tied = table.loc[("A_model", "A_profit5")]
            self.assertEqual(tied.folds_improved, 0)
            constant = table.loc[("A_model", "A_random")]
            np.testing.assert_allclose([constant.period_estimate, constant.period_ci_low, constant.period_ci_high],
                                       .0002 * len(self.gap), atol=1e-14)

    def test_invalid_or_misaligned_books_are_rejected(self):
        d = self.daily
        for bad in [d.iloc[1:], d[d.variant.ne("all")], pd.concat([d, d.iloc[:1]]),
                    d.assign(gross_exposure=np.inf), d.assign(net_return=np.nan),
                    d.assign(fold=d.fold.mask(d.model.eq("A"), "overlap"))]:
            with self.assertRaises(ValueError):
                comparisons(bad, self.cfg)
        for block, count in [(0, 10), (1, 0), (25, 1)]:
            with self.assertRaises(ValueError):
                comparisons(d, {**self.cfg, "inference": {
                    "block_sessions": [block], "resamples": count, "seed": 17}})


if __name__ == "__main__":
    unittest.main()
