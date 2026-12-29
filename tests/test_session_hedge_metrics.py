import unittest

import numpy as np
import pandas as pd

from scripts.session_hedge_metrics import CONTROLS, CORE, summarize


class SessionHedgeMetricsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "screen": {"cost_bps_per_side": 2, "borrow_rate": .01},
            "portfolio": {"annualization": 252, "cost_grid_bps": [0, 2], "borrow_grid": [0., .01]},
            "inference": {"block_sessions": [2, 3], "resamples": 301, "seed": 1729},
        }
        rows = []
        for fold, month, count in [("early", 1, 7), ("late", 7, 5)]:
            dates = pd.bdate_range(pd.Timestamp(2025, month, 2), periods=count)
            for model in "AB":
                for k, variant in enumerate(CORE + CONTROLS):
                    for j, date in enumerate(dates):
                        # A's base book holds cash. Others have nonzero, paired returns.
                        size = k + (model == "B")
                        day = size * j * 1e-5
                        gap = size * (-1)**j * 1e-5
                        rows.append({
                            "model": model, "variant": variant, "trade_date": date, "fold": fold,
                            "intraday_return": day, "overnight_return": gap, "gross_return": day + gap,
                            "turnover": size*.02, "short_dollar_days": size*.01,
                            "etf_turnover": size*.001, "gross_exposure": size*.05,
                            "max_abs_weight": size*.005,
                        })
        self.daily = pd.DataFrame(rows)

    def test_component_statistics_and_primary_costs(self):
        stats, contrasts = summarize(self.daily, self.cfg)
        pooled = stats[stats.fold.eq("pooled")]
        self.assertEqual(len(pooled), 30 * 4)
        scored = self.daily[self.daily.model.eq("B") & self.daily.variant.eq("base_fixed")]
        for fold in ("early", "late", "pooled"):
            part = scored if fold == "pooled" else scored[scored.fold.eq(fold)]
            row = stats[(stats.model == "B") & (stats.variant == "base_fixed")
                        & (stats.fold == fold) & (stats.cost_bps == 2)
                        & (stats.borrow_rate == .01)].iloc[0]
            self.assertAlmostEqual(row.annualized_etf_turnover, .001*252)
            self.assertAlmostEqual(row.annualized_intraday_vol, part.intraday_return.std()*np.sqrt(252))
            self.assertAlmostEqual(row.annualized_overnight_vol, part.overnight_return.std()*np.sqrt(252))
            self.assertAlmostEqual(row.annualized_net,
                                   (part.gross_return.mean() - .02*.0002 - .01*.01/365)*252)
        self.assertAlmostEqual(row.annualized_net, contrasts[
            (contrasts.candidate == "B_base_fixed") & (contrasts.base == "zero")
        ].estimate.iloc[0])

    def test_complete_contrasts_and_shared_draws(self):
        _, contrasts = summarize(self.daily, self.cfg)
        indexed = contrasts.set_index(["candidate", "base", "block_sessions"])
        self.assertTrue(indexed.index.is_unique)
        rows = indexed.xs(3, level="block_sessions")
        self.assertEqual(len(rows), 3*15 + 2*(14+8+4))
        values = ["estimate", "ci_low", "ci_high"]
        np.testing.assert_allclose(rows.loc[("A_base_fixed", "zero"), values], 0)
        # Rebuild paired 3-session block samples, truncating each half-year separately.
        rng = np.random.default_rng([1729, 3])
        sampled = np.zeros(301)
        for n in [7, 5]:
            starts = rng.integers(0, n-2, size=(301, (n+2)//3))
            k = (starts[:, :, None] + np.arange(3)).reshape(301, -1)[:, :n]
            sampled += ((k + (-1)**k)*1e-5 - .02*.0002 - .01*.01/365).sum(axis=1)
        expected = np.quantile(252*sampled/12, [.025, .975])
        for variant in CORE + CONTROLS:
            pair = rows.loc[(f"B_{variant}", f"A_{variant}")]
            np.testing.assert_allclose(pair[["ci_low", "ci_high"]], expected)
            self.assertEqual((pair.folds_improved, pair.folds_total), (2, 2))
        for model in "AB":
            for first, second in [("all_session", "all_fixed"), ("replay_daily", "replay_fixed"),
                                  ("split_fixed", "joint_fixed"), ("refit_daily", "split_fixed"),
                                  ("refit_session", "split_session"), ("refit_session", "refit_daily"),
                                  ("split_session", "base_fixed")]:
                self.assertIn((f"{model}_{first}", f"{model}_{second}"), rows.index)

    def test_core_only_and_reject_missing_dates(self):
        core = self.daily[self.daily.variant.isin(CORE)]
        _, pairs = summarize(core, self.cfg)
        self.assertEqual(len(pairs), 2*(3*9 + 2*(8+4+4)))
        _, shuffled = summarize(core.sample(frac=1, random_state=42), self.cfg)
        pd.testing.assert_frame_equal(pairs, shuffled)
        for table, message in [
            (core.iloc[1:], "Unmatched"),
            (pd.concat([core, core.iloc[:1]]), "Duplicate"),
            (self.daily[self.daily.variant.ne("all_session")], "Unmatched"),
            (core.assign(gross_return=np.nan), "Nonfinite"),
            (core.assign(overnight_return=np.inf), "Nonfinite"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                summarize(table, self.cfg)


if __name__ == "__main__":
    unittest.main()
