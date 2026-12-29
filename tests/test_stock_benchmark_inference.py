import unittest

import numpy as np
import pandas as pd

from scripts.stock_benchmark_inference import comparisons


class StockBenchmarkInferenceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "portfolio": {"annualization": 252},
            "inference": {"block_sessions": [2, 3], "resamples": 200, "seed": 17},
        }
        frame = pd.DataFrame({
            "fold": ["f1"] * 7 + ["f2"] * 5,
            "trade_date": pd.bdate_range("2024-01-02", periods=12),
        })
        i = np.arange(len(frame))
        a = (i % 5 - 2.) * .001
        b = a + np.where(i < 7, (i % 3) * .0001, -.0002)
        self.values = np.column_stack([a, b])
        self.daily = pd.concat([
            frame.assign(variant="A", net_return=a, gross_exposure=.40),
            frame.assign(variant="B", net_return=b, gross_exposure=.40 + (-1.)**i * .01),
            frame.assign(variant="momentum", net_return=-a, gross_exposure=.41),
            frame.assign(variant="reversal", net_return=a - 1e-15, gross_exposure=.42),
            frame.assign(variant="random", net_return=a * .03, gross_exposure=.43),
        ], ignore_index=True)

    def test_coverage_rounding_ties_and_random_sharpe_omission(self):
        rows = comparisons(self.daily, self.cfg)
        self.assertEqual(len(rows), 28)
        pairs = rows[rows.block_sessions.eq(3)].set_index(["candidate", "base"])
        self.assertTrue(pairs.index.is_unique)
        for v in self.daily.variant.unique():
            self.assertIn((v, "zero"), pairs.index)
            if v != "random":
                self.assertIn((v, "random"), pairs.index)
        for m in "AB":
            for v in ("reversal", "momentum"):
                self.assertIn((m, v), pairs.index)
        self.assertEqual(pairs.loc[("A", "reversal"), "folds_improved"], 0)
        random = rows.candidate.eq("random") | rows.base.eq("random")
        for field in ["sharpe_estimate", "sharpe_ci_low", "sharpe_ci_high"]:
            self.assertTrue(rows[field].isna().eq(random).all())
        self.assertTrue(rows.sharpe_resamples.eq(0).eq(random).all())
        self.assertTrue(rows.estimate.notna().all())

    def test_paired_return_and_sharpe_intervals_match_direct_samples(self):
        rows = comparisons(self.daily.sample(frac=1., random_state=42), self.cfg)
        table = rows[rows.block_sessions.eq(3)].set_index(["candidate", "base"])
        row = table.loc[("B", "A")]
        self.assertEqual((row.folds_improved, row.folds_total), (1, 2))
        self.assertAlmostEqual(row.estimate, np.diff(self.values.mean(axis=0))[0] * 252)
        self.assertAlmostEqual(row.mean_gross_gap, 0.)
        self.assertAlmostEqual(row.mean_abs_gross_gap, .01)
        rng = np.random.default_rng([17, 3])
        blocks = []
        for offset, n in [(0, 7), (7, 5)]:
            starts = rng.integers(0, n - 2, size=(200, (n + 2) // 3))
            indices = (starts[:, :, None] + np.arange(3)).reshape(200, -1)[:, :n]
            blocks.append(self.values[offset + indices])
        draws = np.concatenate(blocks, axis=1)
        means = draws.mean(axis=1)
        ratios = means * np.sqrt(252) / draws.std(axis=1, ddof=1)
        actual = self.values.mean(axis=0) * np.sqrt(252) / self.values.std(axis=0, ddof=1)
        self.assertAlmostEqual(row.sharpe_estimate, actual[1] - actual[0])
        self.assertAlmostEqual(table.loc[("A", "zero"), "sharpe_estimate"], actual[0])
        np.testing.assert_allclose([row.ci_low, row.ci_high],
                                   np.quantile((means[:, 1] - means[:, 0]) * 252, [.025, .975]))
        np.testing.assert_allclose([row.sharpe_ci_low, row.sharpe_ci_high],
                                   np.quantile(ratios[:, 1] - ratios[:, 0], [.025, .975]))

    def test_zero_variance_and_unmatched_inputs(self):
        flat = self.daily.copy()
        flat.loc[flat.variant.eq("A"), "net_return"] = 0.
        result = comparisons(flat, self.cfg)
        affected = result.candidate.eq("A") | result.base.eq("A")
        self.assertTrue(result.loc[affected].sharpe_estimate.isna().all())
        for bad in [self.daily.iloc[1:], self.daily.assign(gross_exposure=np.inf),
                    self.daily.assign(net_return=np.nan), pd.concat([self.daily] * 2)]:
            with self.assertRaises(ValueError):
                comparisons(bad, self.cfg)


if __name__ == "__main__":
    unittest.main()
