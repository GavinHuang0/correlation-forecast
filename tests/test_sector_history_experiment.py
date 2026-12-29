import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import sector_history_experiment as study
from scripts import sector_risk_experiment as risk
from scripts import sector_sizing_experiment as sizing
from scripts.build_bollerslev_core_features import sha256_file


class HistoryTests(unittest.TestCase):
    def test_rolling_boundaries_and_strictly_lagged_validation(self):
        frames = []
        for i in range(1, 9):
            date = pd.Timestamp("2020-01-02") + pd.DateOffset(months=6 * (i - 1))
            x = np.arange(6, dtype=float)
            frames.append(pd.DataFrame({
                "fold": f"fold_{i:02d}", "sector": "s", "stock": list("ABCDEF"),
                "benchmark": "ETF", "forecast_date": date, "end_date": date + pd.Timedelta(days=6),
                "rolling_beta": 1., "day_beta": 1., "gap_beta": 1., "daily_beta": 1.,
                "x": x, "day_target": x * .003, "night_target": -x * .001,
                "actual_return": x * .002,
            }))
        panel = pd.concat(frames, ignore_index=True)
        settings = {"start": "2020-01-01", "first_test": 4, "last_test": 8,
                    "estimator": "pairwise_logit"}
        cfg = {"predictors": {"extra": []}, "ranking": {"lambda": .1},
               "screen": {"borrow_rate": .01, "cost_bps_per_side": 2}}
        with patch.object(study.models.data, "features", return_value=["x"]):
            scores, fits = study.rolling_scores(panel, settings, cfg, 4)
            changed = panel.copy()
            changed.loc[changed.fold.eq("fold_08"), "day_target"] *= -10
            repeated, _ = study.rolling_scores(changed, settings, cfg, 4)
        pd.testing.assert_frame_equal(scores, repeated)
        self.assertEqual(fits[fits.model.eq("A")].training_blocks.tolist(), [2, 3, 4, 4, 4])
        self.assertTrue((fits.train_end < fits.valid_start).all())
        self.assertTrue((fits.valid_end < fits.test_start).all())
        self.assertEqual(fits.train_start.max(), pd.Timestamp("2021-01-02"))
        pairs = study.candidates(scores, fits, .02, cfg)
        np.testing.assert_allclose(pairs.expected_gross, .005)
        self.assertEqual(set(pairs.long), {"F"})
        self.assertEqual(set(pairs.short), {"A"})

    def test_frozen_protocols_and_calendar_ties(self):
        for module in [risk, sizing, study]:
            digest = sha256_file(module.PROTOCOL)
            self.assertEqual(digest, module.PROTOCOL.with_suffix(".sha256").read_text().split()[0])
            summary = json.loads((module.RESULTS / "summary.json").read_bytes())
            self.assertEqual(digest, summary["protocol_sha256"])
            for record in summary["overview"]:
                self.assertAlmostEqual(record["annualized_net"], record["annualized_gross"]
                                       - record["annualized_trading_cost"] - record["annualized_borrow_cost"])
        self.assertEqual(summary["verified_identical_folds"], ["fold_04", "fold_05", "fold_06"])
        table = pd.read_csv(study.RESULTS / "portfolio.csv")
        for model in "AB":
            primary = table[(table.cost_bps == 2) & (table.borrow_rate == .01) & (table.model == model)]
            values = primary.pivot(index="fold", columns="variant", values="annualized_net")
            ties = values.loc[summary["verified_identical_folds"]]
            np.testing.assert_array_equal(ties["rolling"], ties["expanding"])


if __name__ == "__main__":
    unittest.main()
