import unittest

import numpy as np
import pandas as pd

from scripts.matched_spread_metrics import VARIANTS, summarize


class MatchedMetricsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "screen": {"cost_bps_per_side": 2, "borrow_rate": .01},
            "portfolio": {"annualization": 252, "cost_grid_bps": [0, 2], "borrow_grid": [0., .01]},
            "inference": {"block_sessions": [2, 3], "resamples": 301, "seed": 1729},
        }
        rows = []
        for fold, month, n in [("early", 1, 7), ("late", 7, 5)]:
            for j, date in enumerate(pd.bdate_range(pd.Timestamp(2025, month, 2), periods=n)):
                for model in "AB":
                    for k, variant in enumerate(VARIANTS):
                        size = 0 if variant == "screened" else k + 1 + (model == "B")
                        day, night = size * j * 1e-5, size * (-1)**j * 1e-5
                        rows.append({
                            "model": model, "variant": variant, "trade_date": date, "fold": fold,
                            "intraday_return": day, "overnight_return": night,
                            "gross_return": day + night, "turnover": size*.02,
                            "short_dollar_days": size*.01, "etf_turnover": size*.001,
                            "gross_exposure": .5 + size*.01*(-1)**j if size else 0.,
                            "max_abs_weight": size*.005,
                        })
        self.daily = pd.DataFrame(rows)

    def test_cash_cost_grid_and_realized_gross(self):
        stats, comparisons = summarize(self.daily, self.cfg)
        pooled = stats[stats.fold.eq("pooled")]
        self.assertEqual(len(pooled), 12 * 4)
        self.assertTrue(pooled[pooled.variant.eq("screened")].annualized_net.eq(0.).all())
        a = pooled.query("model == 'A' and variant == 'day' and cost_bps == 2 and borrow_rate == .01")
        part = self.daily.query("model == 'A' and variant == 'day'")
        self.assertAlmostEqual(a.iloc[0].mean_gross_exposure, part.gross_exposure.mean())
        self.assertAlmostEqual(a.iloc[0].mean_abs_gross_gap_vs_combined, .02)
        self.assertAlmostEqual(a.iloc[0].annualized_etf_turnover, .252)
        expected = (part.gross_return.mean() - .02 * .0002 - .01 * .01 / 365) * 252
        self.assertAlmostEqual(a.iloc[0].annualized_net, expected)
        pair = comparisons.query("candidate == 'A_combined' and base == 'A_day'").iloc[0]
        self.assertAlmostEqual(pair.estimate, expected * 2)
        self.assertAlmostEqual(pair.mean_gross_gap, .02 * 2 / 12)
        self.assertAlmostEqual(pair.mean_abs_gross_gap, .02)

    def test_paired_block_draws_truncate_each_fold_separately(self):
        _, comparisons = summarize(self.daily, self.cfg)
        rows = comparisons.set_index(["candidate", "base", "block_sessions"])
        self.assertTrue(rows.index.is_unique)
        self.assertEqual(len(rows), 2 * (12 + 6 + 2*6))
        rng = np.random.default_rng([1729, 3])
        sampled = np.zeros(301)
        for n in [7, 5]:
            starts = rng.integers(0, n-2, size=(301, (n+2)//3))
            j = (starts[:, :, None] + np.arange(3)).reshape(301, -1)[:, :n]
            sampled += ((j + (-1)**j)*1e-5 - .02*.0002 - .01*.01/365).sum(axis=1)
        expected = np.quantile(252*sampled/12, [.025, .975])
        for variant in VARIANTS:
            pair = rows.loc[(f"B_{variant}", f"A_{variant}", 3)]
            cash = variant == "screened"
            np.testing.assert_allclose(pair[["ci_low", "ci_high"]], 0 if cash else expected)
            self.assertEqual((pair.folds_improved, pair.folds_total), (0 if cash else 2, 2))
        for model in "AB":
            self.assertIn((f"{model}_day", f"{model}_night", 2), rows.index)
            for v in ("day", "night", "recent", "equal", "screened"):
                self.assertIn((f"{model}_combined", f"{model}_{v}", 2), rows.index)

    def test_require_complete_finite_matched_dates(self):
        for table, message in [
            (self.daily.iloc[1:], "Unmatched"),
            (pd.concat([self.daily, self.daily.iloc[:1]]), "Duplicate"),
            (self.daily.assign(gross_exposure=np.inf), "Nonfinite"),
            (self.daily.assign(gross_return=np.nan), "Nonfinite"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                summarize(table, self.cfg)


if __name__ == "__main__":
    unittest.main()
