import json
import unittest

import pandas as pd

from scripts import matched_spread_experiment as study
from scripts.build_bollerslev_core_features import sha256_file


class MatchedBookTests(unittest.TestCase):
    def test_check_gross_per_sector_and_initial_trades(self):
        date = pd.Timestamp("2024-01-02")
        pairs = pd.DataFrame({
            "fold": "f", "forecast_date": date, "sector": ["s1", "s2"],
            "hedge": [0., -.5], "entry_weight": [.01, .008],
        })
        positions = pd.DataFrame({
            "fold": "f", "trade_date": date,
            "trade_open": [.01, -.01, .008, -.008, -.004],
        })
        self.assertAlmostEqual(study.check_entries(pairs, positions, .02), 0.)
        with self.assertRaises(AssertionError):
            study.check_entries(pairs, positions.iloc[:-1], .02)
        with self.assertRaises(AssertionError):
            study.check_entries(pairs.assign(entry_weight=.01), positions, .02)

    def test_recent_matches_raw_v3_picks_except_fallback(self):
        date = pd.Timestamp("2024-01-02")
        keys = {"forecast_date": date, "sector": "s", "fold": "f"}
        prior = pd.DataFrame({
            **keys, "model": ["A"] * 6 + ["B"] * 6, "stock": list("ABCDEF") * 2,
            "benchmark": "ETF", "end_date": date + pd.Timedelta(days=6), "rolling_beta": 1.,
            "score": [0, 1, 2, 3, 4, 5] + [0] * 6,
        })
        matched = pd.DataFrame({**keys, "variant": "recent", "model": ["A", "B"],
                                "long": ["F", "B"], "short": ["A", "C"]})
        cal = pd.DataFrame({"fold": "f", "model": ["A", "B"], "recent_fallback": [False, True]})
        self.assertEqual(study.check_recent(matched, prior, cal), 1)
        with self.assertRaises(AssertionError):
            study.check_recent(matched.assign(long="E"), prior, cal)

    def test_archived_experiment_integrity(self):
        digest = sha256_file(study.PROTOCOL)
        self.assertEqual(digest, study.PROTOCOL.with_suffix(".sha256").read_text().split()[0])
        summary = json.loads((study.RESULTS / "summary.json").read_bytes())
        self.assertEqual(digest, summary["protocol_sha256"])
        self.assertEqual(set(summary["studies"]), {"primary", "long_ab", "nonlinear"})
        for name, report in summary["studies"].items():
            for field in ["max_v3_raw_score_error", "max_v3_daily_error", "max_entry_gross_error"]:
                self.assertLess(report["checks"][field], 1e-12)
            self.assertEqual(len(report["pooled"]), 12)
            for row in report["pooled"]:
                self.assertAlmostEqual(row["annualized_net"], row["annualized_intraday"]
                                       + row["annualized_overnight"]
                                       - row["annualized_trading_cost"] - row["annualized_borrow_cost"])
                self.assertAlmostEqual(row["net_per_mean_gross"] * row["mean_gross_exposure"],
                                       row["annualized_net"])
                if name == "primary" and row["variant"] != "screened":
                    self.assertEqual(row["days"], row["active_days"])


if __name__ == "__main__":
    unittest.main()
