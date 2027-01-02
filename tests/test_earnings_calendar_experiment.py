"""Time and isolation contracts for the 30-company earnings calendar experiment."""

import unittest

import numpy as np
import pandas as pd

from scripts import earnings_calendar_experiment as experiment


class EarningsCalendarTests(unittest.TestCase):
    def setUp(self):
        self.sessions = pd.bdate_range("2023-01-02", "2024-06-28")
        self.events = pd.DataFrame({
            "stock": ["A", "B", "C"],
            "reported_date": pd.to_datetime(["2023-01-06"] * 3),
            "session": ["pre-market", "post-market", "unknown"],
            "reaction_date": pd.to_datetime(["2023-01-06", "2023-01-09", None]),
        })
        self.rows = pd.MultiIndex.from_product([
            self.sessions, ["S"], list("ABCDEF")
        ], names=experiment.news.KEYS).to_frame(index=False)
        self.rows["benchmark"] = "ETF"

    def test_pre_post_weekend_and_unknown_fallback(self):
        one = experiment.projection_windows(self.events, self.sessions, 1, 13)
        fri, mon = pd.Timestamp("2023-04-07"), pd.Timestamp("2023-04-10")
        self.assertEqual(set(one), {(fri, "A"), (mon, "B"), (fri, "C"), (mon, "C")})
        five = experiment.projection_windows(self.events, self.sessions, 5, 13)
        self.assertEqual(len(five), 16)
        self.assertIn((pd.Timestamp("2023-04-03"), "A"), five)
        self.assertNotIn((pd.Timestamp("2023-04-03"), "B"), five)
        no_friday = self.sessions.drop(fri)
        holiday = experiment.projection_windows(self.events, no_friday, 1, 13)
        self.assertIn((mon, "A"), holiday)
        self.assertIn((mon, "B"), holiday)
        self.assertEqual(len(holiday), 4)
        with self.assertRaisesRegex(ValueError, "lagged projection"):
            experiment.projection_windows(self.events, self.sessions, 1, 0)

    def test_future_edits_cannot_change_projection_and_oracle_is_separate(self):
        extra = pd.DataFrame({
            "stock": ["B", "D", "E"],
            "reported_date": pd.to_datetime(["2023-04-07", "2023-04-10", "2023-04-11"]),
            "session": ["post-market", "pre-market", "post-market"],
            "reaction_date": pd.to_datetime(["2023-04-10", "2023-04-10", "2023-04-12"]),
        })
        origin = self.rows.loc[self.rows.forecast_date.eq("2023-04-07")].copy()
        combined = pd.concat([self.events, extra], ignore_index=True)
        base = experiment.projected_features(origin, self.events, self.events, self.sessions, 5)
        edited = experiment.projected_features(
            origin, combined.assign(reaction_date=pd.NaT), self.events, self.sessions, 5
        )
        pd.testing.assert_frame_equal(base, edited)
        models = experiment.projection_models(["fixed"])
        self.assertFalse(any("observed" in field for fields in models.values() for field in fields))
        ex_post = experiment.oracle_features(origin, combined, self.sessions, 5)
        self.assertTrue(ex_post.loc[ex_post.stock.eq("D"), "observed_timed"].eq(1).all())
        self.assertTrue(base.loc[base.stock.eq("D"), experiment.TIMED].eq(0).all().all())
        with self.assertRaisesRegex(ValueError, "reaction day"):
            experiment.oracle_features(origin, combined.assign(reaction_date=pd.NaT), self.sessions, 5)

    def test_day_specific_donor_and_signal_age(self):
        sample = self.rows.iloc[:12].copy()
        sample["timed13"] = np.arange(12)
        sample["timed52"] = 100 + np.arange(12)
        experiment.add_donors(sample)
        self.assertEqual(sample.donor13.iloc[[0, 5, 6, 11]].tolist(), [1, 0, 7, 6])
        self.assertEqual(sample.donor52.iloc[[0, 5, 6, 11]].tolist(), [101, 100, 107, 106])
        with self.assertRaisesRegex(ValueError, "60 days"):
            sparse = self.sessions[:4].union(self.sessions[69:75])
            experiment.projection_windows(self.events, sparse, 5, 13)

    def test_maturity_and_earlier_labels_only(self):
        frame = self.rows.iloc[:36:6].reset_index(drop=True)
        frame["fold"] = ["fold_07", "fold_07", "fold_08", "fold_08", "fold_09", "fold_09"]
        frame["end_date"] = frame.forecast_date
        frame["target"] = "t1_etf"
        frame["predicted_fisher_z"] = 0.5
        frame["actual_fisher_z"] = [0.2, 0.6, 0.4, 0.6, 0.9, 0.3]
        frame["actual_correlation"] = np.tanh(frame.actual_fisher_z)
        inputs = frame[experiment.news.KEYS].assign(feature=[1, 0, 1, 0, 1, 0])
        results = experiment.fit(frame, inputs, ("fold_09",), {"candidate": ["feature"]})
        np.testing.assert_allclose(results.candidate, [0.3, 0.5])
        frame.loc[3, "end_date"] = frame.forecast_date.iloc[4]
        with self.assertRaisesRegex(ValueError, "immature"):
            experiment.fit(frame, inputs, ("fold_09",), {"candidate": ["feature"]})

    def test_shared_draws_match_v4_intervals(self):
        frame = self.rows.iloc[0:150:6].copy()
        frame["fold"] = ["fold_09"] * 12 + ["fold_10"] * 13
        frame["target"] = "t1_etf"
        frame["actual_fisher_z"] = np.linspace(0.2, 0.9, len(frame))
        frame["actual_correlation"] = np.tanh(frame.actual_fisher_z)
        frame["base"] = 0.5
        frame["candidate"] = 0.55
        pairs = [("candidate", "base")]
        result = experiment.scores(frame, pairs, "test")[0]
        expected = experiment.news.scores(frame, pairs, stocks_per_day=1).iloc[0]
        for field in ("mse_gain_pct", "lo_pct", "hi_pct", "fold_09", "fold_10"):
            self.assertAlmostEqual(result[field], expected[field], places=10)


if __name__ == "__main__":
    unittest.main()
