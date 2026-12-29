from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scripts.spread_return_inference import compare


class SpreadReturnInferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "inference": {"block_sessions": [2, 3], "resamples": 301, "seed": 1729},
            "portfolio": {"annualization": 252},
        }
        forecasts = []
        portfolio = []
        for fold, month in [("early", 1), ("late", 7)]:
            dates = pd.bdate_range(pd.Timestamp(2024, month, 2), periods=9)
            for day, date in enumerate(dates):
                for model in "ABC":
                    # Holding windows continue four days beyond the last forecast.
                    ret = 0.001 * day + {"A": 0, "B": 0.0001, "C": -0.0002}[model]
                    portfolio.append((fold, date, model, ret))
                    if day >= 5:
                        continue
                    for stock in range(1 if day % 2 else 3):
                        actual = 0.015625 * (stock + 1)
                        error = 0.0078125 * (day + 1)
                        if model == "B":
                            error *= 0.5
                        if model == "C":
                            error *= 2 if fold == "early" else 0.25
                        forecasts.append(
                            (fold, date, model, str(stock), "S", actual, actual + error)
                        )
        self.predictions = pd.DataFrame(
            forecasts, columns=[
                "fold", "forecast_date", "model", "stock", "sector",
                "actual_return", "predicted_return",
            ],
        )
        self.daily = pd.DataFrame(
            portfolio, columns=["fold", "trade_date", "model", "net_return"]
        )

    def test_paired_effects_zero_baselines_and_fold_counts(self) -> None:
        result = compare(self.predictions, self.daily, self.config)
        self.assertEqual(len(result), 24)
        keys = ["metric", "candidate", "base", "block_sessions"]
        indexed = result.set_index(keys)
        self.assertTrue(indexed.index.is_unique)
        for block in [2, 3]:
            b = indexed.loc[("mse_reduction", "B", "A", block)]
            self.assertEqual(b.folds_improved, 2)
            self.assertEqual(b.folds_total, 2)
            np.testing.assert_allclose(b[["estimate", "ci_low", "ci_high"]], 0.75)
            c = indexed.loc[("mse_reduction", "C", "B", block)]
            self.assertEqual(c.folds_improved, 1)
            self.assertAlmostEqual(c.estimate, 1 - (4**2 + 0.5**2) / 2)
            profit = indexed.loc[("net_annualized_difference", "B", "A", block)]
            np.testing.assert_allclose(profit[["estimate", "ci_low", "ci_high"]], 0.0252)
            absolute = indexed.loc[("net_annualized_difference", "C", "zero", block)]
            self.assertAlmostEqual(absolute.estimate, 252 * 0.0038)
            baseline = indexed.loc[("mse_reduction", "A", "zero", block)]
            model_a = self.predictions[self.predictions.model.eq("A")]
            total_error = ((model_a.predicted_return - model_a.actual_return) ** 2).sum()
            self.assertAlmostEqual(
                baseline.estimate, 1 - total_error / (model_a.actual_return**2).sum()
            )

    def test_intervals_match_explicit_whole_date_resampling(self) -> None:
        # Independently enumerate the sampled rows in each 5-date fold. Two
        # non-wrapping 3-date blocks produce a final 2-date partial block.
        rng = np.random.default_rng([1729, 3])
        result = compare(self.predictions, self.daily, self.config)
        a = self.predictions[self.predictions.model.eq("A")].copy()
        a["loss"] = (a.predicted_return - a.actual_return) ** 2
        a["zero"] = a.actual_return**2
        totals = np.zeros((301, 2))
        for _, fold in a.groupby("fold"):
            days = fold.groupby("forecast_date")[["loss", "zero"]].sum().to_numpy()
            for i in range(301):
                j, k = rng.integers(0, 3, 2)
                totals[i] += days[j : j + 3].sum(axis=0) + days[k : k + 2].sum(axis=0)
        limits = np.quantile(1 - totals[:, 0] / totals[:, 1], [0.025, 0.975])
        row = result.query(
            "metric == 'mse_reduction' and candidate == 'A' and base == 'zero' and block_sessions == 3"
        ).iloc[0]
        np.testing.assert_allclose([row.ci_low, row.ci_high], limits)

    def test_two_models_and_shuffled_order(self) -> None:
        predictions = self.predictions[self.predictions.model.ne("C")]
        daily = self.daily[self.daily.model.ne("C")]
        result = compare(predictions, daily, self.config)
        self.assertEqual(len(result), 12)
        shuffled = compare(
            predictions.sample(frac=1, random_state=3),
            daily.sample(frac=1, random_state=7),
            self.config,
        )
        pd.testing.assert_frame_equal(result, shuffled)

    def test_reject_nonpaired_samples(self) -> None:
        p, d = self.predictions, self.daily
        different = p.copy()
        different.loc[0, "actual_return"] += 1
        for predictions, daily, error in [
            (p.iloc[1:], d, "Unmatched"),
            (p, d.iloc[1:], "Unmatched"),
            (different, d, "Actual returns"),
            (pd.concat([p, p.iloc[:1]]), d, "Duplicate"),
            (p, d.assign(net_return=np.inf), "nonfinite"),
            (p, d.iloc[3:], "calendar"),
            (p, d[d.model.ne("B")], "matching"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                compare(predictions, daily, self.config)

    def test_reject_short_folds_or_zero_loss_baseline(self) -> None:
        self.config["inference"]["block_sessions"] = [6]
        with self.assertRaisesRegex(ValueError, "exceeds"):
            compare(self.predictions, self.daily, self.config)
        self.config["inference"]["block_sessions"] = [3]
        with self.assertRaisesRegex(ValueError, "zero loss"):
            compare(self.predictions.assign(actual_return=0.0), self.daily, self.config)


if __name__ == "__main__":
    unittest.main()
