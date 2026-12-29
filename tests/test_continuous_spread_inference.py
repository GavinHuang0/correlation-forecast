import unittest

import numpy as np
import pandas as pd

from scripts.continuous_spread_inference import compare


class ContinuousSpreadInferenceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "portfolio": {"annualization": 252},
            "inference": {"block_sessions": [2, 3], "seed": 1729, "resamples": 301},
        }
        daily, ranks = [], []
        for fold, month in [("early", 1), ("late", 7)]:
            dates = pd.bdate_range(pd.Timestamp(2023, month, 2), periods=9)
            for i, date in enumerate(dates):
                for model in "AB":
                    for variant, multiple in [
                        ("screened", 0), ("all", 1), ("replay", 2), ("intraday", 3)
                    ]:
                        value = multiple * (i - 3) / 1024
                        if model == "B":
                            value += (1 if fold == "early" else -2) / 1024
                        daily.append((fold, date, model, variant, value))
                    if i < 5:  # Last four dates are holding-only days.
                        for sector in range(i % 3 + 1):
                            value = (i - 2) / 8 if model == "A" else (sector + 1) / 8
                            ranks.append((fold, date, sector, model, value))
        self.daily = pd.DataFrame(
            daily, columns=["fold", "trade_date", "model", "variant", "net_return"]
        )
        self.ranks = pd.DataFrame(
            ranks, columns=["fold", "forecast_date", "sector", "model", "rank_ic"]
        )

    def test_all_contrasts_and_cash_days(self):
        result = compare(self.daily, self.ranks, self.cfg)
        keys = ["metric", "candidate", "base", "block_sessions"]
        self.assertEqual(len(result), 2 * (8 + 4 + 6 + 3))
        self.assertFalse(result.duplicated(keys).any())
        rows = result.set_index(keys)
        values = ["estimate", "ci_low", "ci_high"]
        for block in [2, 3]:
            net = rows.loc["annualized_net"]
            flat = net.loc[("A_screened", "zero", block)]
            np.testing.assert_allclose(flat[values], 0)
            self.assertEqual(flat.folds_improved, 0)
            for variant in ["screened", "all", "replay", "intraday"]:
                pair = net.loc[(f"B_{variant}", f"A_{variant}", block)]
                np.testing.assert_allclose(pair[values], -0.5 / 1024 * 252)
                self.assertEqual(pair.folds_total, 2)
                self.assertEqual(pair.folds_improved, 1)
            for model in "AB":
                for x, y in [("screened", "all"), ("all", "replay"), ("replay", "intraday")]:
                    pair = net.loc[(f"{model}_{x}", f"{model}_{y}", block)]
                    self.assertAlmostEqual(pair.estimate, -252 / 1024)
            means = self.ranks.groupby("model").rank_ic.mean()
            rank = rows.loc["rank_ic"]
            for model in "AB":
                self.assertAlmostEqual(rank.loc[(model, "zero", block)].estimate, means[model])
            self.assertAlmostEqual(rank.loc[("B", "A", block)].estimate, means.B - means.A)

    def test_draws_match_explicit_date_sampling_with_unequal_sector_counts(self):
        result = compare(self.daily, self.ranks, self.cfg)
        rng = np.random.default_rng([1729, 3])
        # Three complete blocks per nine trading days in each of two folds.
        simulated_net = np.zeros(301)
        for _ in range(2):
            starts = rng.integers(0, 7, size=(301, 3))
            idx = (starts[:, :, None] + np.arange(3)).reshape(301, 9)
            simulated_net += ((idx - 3) / 1024).sum(axis=1) * 252 / 18
        # Take two blocks per five entry days, keeping all sectors in each
        # sampled date. The second block contributes its first two dates.
        samples = [[] for _ in range(301)]
        for _ in range(2):
            for sample in samples:
                j, k = rng.integers(0, 3, size=2)
                for i in [j, j+1, j+2, k, k+1]:
                    for sector in range(i % 3 + 1):
                        sample.append((sector + 1) / 8 - (i - 2) / 8)
        index = result.set_index(["metric", "candidate", "base", "block_sessions"])
        for key, draws in [
            (("annualized_net", "A_all", "zero", 3), simulated_net),
            (("rank_ic", "B", "A", 3), [np.mean(x) for x in samples]),
        ]:
            expected = np.quantile(draws, [.025, .975])
            np.testing.assert_allclose(index.loc[key][["ci_low", "ci_high"]], expected)

    def test_without_replay_and_shuffled_inputs(self):
        daily = self.daily[self.daily.variant.isin(["screened", "all"])]
        result = compare(daily, self.ranks, self.cfg)
        self.assertEqual(len(result), 2 * (4 + 2 + 2 + 3))
        shuffled = compare(
            daily.sample(frac=1, random_state=1),
            self.ranks.sample(frac=1, random_state=2), self.cfg,
        )
        pd.testing.assert_frame_equal(result, shuffled)

    def test_reject_bad_pairs_and_incomplete_controls(self):
        d, r = self.daily, self.ranks
        for daily, ranks, error in [
            (pd.concat([d, d.iloc[:1]]), r, "Duplicate"),
            (d, pd.concat([r, r.iloc[:1]]), "Duplicate"),
            (d.iloc[1:], r, "Unmatched"),
            (d, r.iloc[1:], "Unmatched"),
            (d[d.variant.ne("intraday")], r, "Expected"),
            (d[d.model.ne("B")], r, "Expected"),
            (d, r[r.model.ne("B")], "Unmatched"),
            (d, r.assign(rank_ic=np.nan), "Nonfinite"),
            (d.assign(net_return=np.inf), r, "Nonfinite"),
            (d[d.trade_date != d.trade_date.min()], r, "calendar"),
            (d, r.assign(fold="other"), "calendar"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                compare(daily, ranks, self.cfg)

    def test_reject_blocks_longer_than_entry_sample(self):
        self.cfg["inference"]["block_sessions"] = [6]
        with self.assertRaisesRegex(ValueError, "exceeds"):
            compare(self.daily, self.ranks, self.cfg)


if __name__ == "__main__":
    unittest.main()
