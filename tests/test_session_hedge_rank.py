import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import session_hedge_experiment as experiment
from scripts import session_hedge_rank as rank
from scripts.build_bollerslev_core_features import sha256_file


CONFIG = json.loads(Path("config/spread_return_v2.json").read_bytes())


class SessionRankingTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(6, dtype=float)
        self.group = pd.DataFrame({
            "fold": "fold_09", "sector": "s", "stock": list("ABCDEF"),
            "benchmark": "etf", "forecast_date": pd.Timestamp("2024-01-02"),
            "end_date": pd.Timestamp("2024-01-08"),
            "rolling_beta": 1., "day_beta": 1.5 - x / 5, "gap_beta": .5 + x / 5,
            "daily_beta": .5 + x / 10, "score": x * .0005,
            "x": x, "day_target": x * .002, "night_target": x * .001,
        })

    def test_four_nights_include_eight_switches_and_net_short_borrow(self):
        row = rank.select_pairs(self.group, "session", CONFIG).iloc[0]
        self.assertEqual((row.long, row.short), ("F", "A"))
        self.assertEqual((row.hedge, row.gap_hedge), (1., -1.))
        self.assertAlmostEqual(row.cost_hurdle, .0002 * (4 + 2 + 8 * 2) + .01 * 6 / 365 * 2)
        self.assertFalse(row.accepted)
        flipped = self.group.assign(gap_beta=self.group.day_beta)
        cheaper = rank.select_pairs(flipped, "session", CONFIG).iloc[0]
        self.assertAlmostEqual(cheaper.cost_hurdle, .0002 * 6 + .01 * 6 / 365)
        self.assertTrue(cheaper.accepted)

    def test_daily_and_fixed_have_one_entry_hedge(self):
        for hedge, h in [("fixed", 0.), ("daily", -.5)]:
            row = rank.select_pairs(self.group, hedge, CONFIG).iloc[0]
            self.assertEqual((row.hedge, row.gap_hedge), (h, h))
            self.assertAlmostEqual(row.cost_hurdle, .0002*(4 - 2*h) + .01*6/365*(1-h))
            self.assertTrue(row.accepted)
        with self.assertRaises(ValueError):
            rank.select_pairs(self.group, "unknown", CONFIG)

    def test_ties_and_future_outcomes_cannot_create_trades(self):
        tied = self.group.assign(score=0.)
        result = rank.select_pairs(tied, "session", CONFIG)
        self.assertEqual(result.entry_weight.iloc[0], 0.)
        self.assertFalse(result.accepted.any())
        pd.testing.assert_frame_equal(result, rank.select_pairs(
            tied.assign(day_target=100., night_target=-1., actual_return=99.), "session", CONFIG
        ))

    def fit(self, train, valid, test):
        return rank.train_block(train, valid, test, ["x"], ["day", "night"],
                                "pairwise_logit", CONFIG["ranking"])

    def test_components_in_return_units_without_any_test_outcomes(self):
        g = self.group
        test = g[rank.ENTRY + ["x"]]
        scored, _ = self.fit(g, g, test)
        np.testing.assert_allclose(scored.score, scored.night_pred + scored.day_pred)
        self.assertAlmostEqual(scored.score.max() - scored.score.min(), .015)
        losing = g.assign(night_target=-g.night_target)
        filtered, fit = self.fit(g, losing, test)
        self.assertEqual(fit["fits"]["night"]["calibration_slope"], 0.)
        np.testing.assert_allclose(filtered.score, scored.day_pred)

    def test_only_training_rows_supply_medians(self):
        test = self.group[rank.ENTRY].assign(x=[np.nan, 20., 30., 40., 50., 60.])
        left, diagnostics = self.fit(self.group, self.group, test)
        self.assertEqual(diagnostics["medians"]["x"], 2.5)
        right, _ = self.fit(self.group, self.group, test.fillna(2.5))
        pd.testing.assert_frame_equal(left, right)
        with self.assertRaises(ValueError):
            self.fit(self.group.assign(x=np.nan), self.group, test)

    def test_sector_contributions_include_etf_costs_and_idle_days(self):
        names = pd.Series({"A": "s", "etf": "s", "B": "other"})
        pos = pd.DataFrame({
            "symbol": ["A", "etf"], "gross_return": [.02, -.01],
            "intraday_return": [.02, 0.], "overnight_return": [0., -.01],
            "turnover": [2., 1.], "short_dollar_days": [0., 2.],
        })
        rows = experiment.sector_contributions(pos, names, range(252), CONFIG).set_index("sector")
        self.assertEqual(rows.loc["other", "net_return"], 0.)
        self.assertAlmostEqual(rows.loc["s", "net_return"], .01 - .0002 * 3 - .01 * 2/365)

    def test_protocol_matches_archived_summary(self):
        path = experiment.PROTOCOL
        digest = sha256_file(path)
        self.assertEqual(digest, path.with_suffix(".sha256").read_text().split()[0])
        summary = json.loads((experiment.RESULTS / "summary.json").read_bytes())
        self.assertEqual(digest, summary["protocol_sha256"])
        self.assertEqual(set(summary["studies"]), set(CONFIG["studies"]))
        for name, study in summary["studies"].items():
            self.assertLess(max(study["v2_max_daily_discrepancy"].values()), 1e-12)
            self.assertEqual(len(study["portfolio"]), 30 if name == "primary" else 18)
            for row in study["portfolio"]:
                self.assertAlmostEqual(
                    row["annualized_intraday"] + row["annualized_overnight"]
                    - row["annualized_trading_cost"] - row["annualized_borrow_cost"],
                    row["annualized_net"],
                )


if __name__ == "__main__":
    unittest.main()
