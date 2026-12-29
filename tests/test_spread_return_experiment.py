"""Target timing, nested features, validation and reported-result checks."""

import json
import unittest

import numpy as np
import pandas as pd

from scripts import spread_return_data as data
from scripts import spread_return_experiment as experiment
from scripts.build_bollerslev_core_features import sha256_file


CONFIG = json.loads(data.PROTOCOL.read_bytes())


class SpreadReturnTests(unittest.TestCase):
    def test_target_uses_only_five_official_sessions_and_entry_beta(self):
        dates = pd.bdate_range("2024-01-02", periods=8).delete(3)
        assets = pd.DataFrame({
            "trade_date": dates,
            "S": [.8, .01, .02, .03, -.01, .01, -.8],
            "E": [-.5, .01, -.01, .02, -.01, .01, .5],
        }).melt(id_vars="trade_date", var_name="symbol", value_name="rth_simple_return")
        signals = pd.DataFrame({
            "forecast_date": [dates[1]], "stock": ["S"], "benchmark": ["E"],
            "rolling_beta": [1.5],
        })
        result = data.attach_target(signals, assets, dates)
        self.assertEqual(result.end_date.iloc[0], dates[5])
        self.assertAlmostEqual(result.actual_return.iloc[0], .06 - 1.5 * .02)
        with self.assertRaisesRegex(ValueError, "Missing spread"):
            data.attach_target(signals, assets.drop(2), dates)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            data.attach_target(signals.assign(forecast_date=dates[-4]), assets, dates)

    def test_nested_features(self):
        for family in ("ridge", "xgboost"):
            features = experiment.feature_sets(CONFIG, family)
            a, b, c = [set(features[m]) for m in "ABC"]
            self.assertTrue(a < b < c)
            self.assertIn("persistence_correlation", a)
            self.assertIn("predicted_correlation_change", b - a)
            self.assertIn("divergence_x_change", b - a)
            self.assertEqual(c - b, set(data.NEWS + ["divergence_x_" + n for n in data.NEWS]))
            self.assertFalse(any(k.startswith(("actual_", "target_", "predicted_")) for k in a))
            self.assertNotIn("actual_return", c)
            self.assertEqual(len(c), len(features["C"]))

    def test_boundary_overlap_rejected(self):
        starts = pd.to_datetime(["2023-03-01", "2023-07-03", "2024-01-02"])
        panel = pd.DataFrame({
            "fold": ["fold_07", "fold_08", "fold_09"],
            "forecast_date": starts, "end_date": starts + pd.Timedelta(days=6),
        })
        self.assertEqual(len(experiment.fold_parts(panel, 9)), 3)
        panel.loc[1, "end_date"] = starts[2]
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            experiment.fold_parts(panel, 9)

    def test_ridge_fit_does_not_use_other_test_rows(self):
        train = pd.DataFrame({"x": [-2., 0., 1.], "actual_return": [.01, -.02, -.01]})
        valid = pd.DataFrame({"x": [0.5, 0.4], "actual_return": [.04, -.01]})
        args = (train, valid, pd.DataFrame({"x": [-1., 0.7]}), "ridge", CONFIG)
        pred, state = experiment.fit_predict(*args)
        args[2].loc[1, "x"] = 1e8
        new_pred, new_state = experiment.fit_predict(*args)
        self.assertEqual(state, new_state)
        self.assertAlmostEqual(pred[0], new_pred[0])
        self.assertAlmostEqual(state["means"][0], pd.concat([train, valid]).x.mean())

    def test_sector_rank_and_zero_benchmark(self):
        frame = pd.DataFrame({
            "model": "A", "fold": "fold_09", "sector": ["s", "s", "u", "u"],
            "forecast_date": pd.Timestamp("2024-01-02"),
            "actual_return": [-.01, .01, -.01, .01],
            "predicted_return": [-.01, .01, .01, -.01],
        })
        row = experiment.forecast_metrics(frame).iloc[0]
        self.assertAlmostEqual(row.sector_rank_ic, 0.)
        self.assertAlmostEqual(row.sign_accuracy, .5)
        self.assertAlmostEqual(row.zero_rmse, .01)
        self.assertAlmostEqual(row.r2_vs_zero, -1.)

    def test_protocol_lock_and_compact_evidence(self):
        """Only checked-in output is required, never downloaded market data."""
        digest = sha256_file(data.PROTOCOL)
        self.assertEqual(digest, data.PROTOCOL.with_suffix(".sha256").read_text().split()[0])
        summary = json.loads((experiment.RESULTS / "summary.json").read_bytes())
        self.assertEqual(summary["protocol_sha256"], digest)
        for name, study in CONFIG["studies"].items():
            report = summary["studies"][name]
            by_model = {item["model"]: item for item in report["forecast"]}
            self.assertEqual(set(by_model), set(study["models"]))
            self.assertEqual(len({m["rows"] for m in by_model.values()}), 1)
            a, b = by_model["A"], by_model["B"]
            observed = next(
                item for item in report["paired"]
                if item["metric"] == "mse_reduction"
                and item["candidate"] == "B" and item["base"] == "A"
            )
            self.assertAlmostEqual(observed["estimate"], 1 - b["mse"] / a["mse"])
            for m in by_model.values():
                self.assertAlmostEqual(np.sqrt(m["mse"]), m["rmse"])
                self.assertAlmostEqual(1 - m["mse"] / m["zero_rmse"]**2, m["r2_vs_zero"])
            for arm in report["portfolio"]:
                self.assertAlmostEqual(
                    arm["annualized_transaction_cost"],
                    arm["annualized_turnover"] * CONFIG["portfolio"]["primary_cost_bps"] / 10000,
                )


if __name__ == "__main__":
    unittest.main()
