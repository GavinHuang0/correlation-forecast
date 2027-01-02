"""Verify the post-earnings clock, selection rules and profile controls."""
import unittest

import numpy as np
import pandas as pd

from scripts import earnings_persistence as study
from scripts import earnings_persistence_analysis as analysis


def keys(*entries):
    return pd.MultiIndex.from_tuples([(pd.Timestamp(day), stock) for day, stock in entries], names=study.KEYS)


class PersistenceTests(unittest.TestCase):
    def test_lag_is_strict_and_counts_exchange_sessions_not_forecast_rows(self):
        market = pd.to_datetime(["2025-05-22", "2025-05-23", "2025-05-27", "2025-05-28", "2025-05-29"])
        origins = keys(("2025-05-23", "A"), ("2025-05-27", "A"), ("2025-05-29", "A"),
                       ("2025-05-29", "B"), ("2025-05-28", "C"))
        signals = keys(("2025-05-23", "B"), ("2025-05-27", "A"), ("2025-05-23", "A"))
        ages = study.previous_age(origins, signals, market)
        np.testing.assert_array_equal(ages, [np.inf, 1, 2, 3, np.inf])
        one = study.ea.recent_flags(signals, market, length=1)
        np.testing.assert_array_equal(ages == 1, origins.isin(one))

    def test_no_future_event_changes_earlier_decisions(self):
        days = pd.bdate_range("2024-06-03", periods=8)
        origins = keys(*[(d, "A") for d in days])
        once = study.previous_age(origins, keys((days[0], "A")), days)
        twice = study.previous_age(origins, keys((days[0], "A"), (days[5], "A")), days)
        np.testing.assert_array_equal(once[:6], twice[:6])
        self.assertEqual(twice[6], 1)
        with self.assertRaises(ValueError):
            study.previous_age(origins, keys(("2024-06-09", "A")), days)

    def test_widths_decay_and_disjoint_bins(self):
        age = np.array([1, 2, 3, 5, 6, 10, 11, 20, 21, 30, 31, np.inf])
        features = study.window_features(age)
        self.assertEqual(features["w02"].sum(), 2)
        self.assertEqual(features["w05"].sum(), 4)
        bins = sum(features[f"bin{end:02}"] for _, end in study.BANDS)
        np.testing.assert_array_equal(bins, features["w30"])
        np.testing.assert_array_equal(features["decay_one"][:3], [1., .5, .25])
        self.assertEqual(features["decay_one"][-2:].sum(), 0)

    def test_five_session_notice_cannot_start_a_post_window(self):
        days = pd.bdate_range("2025-05-01", periods=15)
        stocks = ["A", "B"]
        frame = pd.DataFrame([(d, "S", s) for d in days for s in stocks], columns=study.news.KEYS)
        day_zero = keys((days[7], "A"))
        five = keys(*[(d, "A") for d in days[3:8]])
        empty = day_zero[:0]
        flags = {1: (day_zero, day_zero), 5: (five, five)}
        past = pd.DataFrame({"stock": ["B"], "reported_date": [days[0] - pd.Timedelta(days=91)]})
        features, _, _ = study.design(frame, days, past, empty, flags, 5)
        self.assertEqual(features.scheduled.sum(), 5)
        self.assertEqual(frame.loc[features.w01.eq(1), "forecast_date"].tolist(), [days[8]])
        self.assertEqual(frame.loc[features.donor1.eq(1), "stock"].tolist(), ["B"])

    def test_only_notice_starts_the_notice_only_window(self):
        days = pd.bdate_range("2025-05-01", periods=15)
        frame = pd.DataFrame([(d, "S", s) for d in days for s in ["A", "B"]], columns=study.news.KEYS)
        notice = keys((days[1], "A"))
        filing = keys((days[2], "A"), (days[3], "B"))
        past = pd.DataFrame({"stock": ["B"], "reported_date": [days[0] - pd.Timedelta(days=91)]})
        features, arms, _ = study.design(frame, days, past, filing, {1: (notice, notice)}, 1)
        self.assertEqual(frame.loc[features.notices2.eq(1), "forecast_date"].tolist(), list(days[2:4]))
        self.assertEqual(features.w02.sum(), 5)
        self.assertEqual(features.loc[features.stock.eq("B"), "notices30"].sum(), 0)
        for base in ("fixed", "level"):
            for width in study.WIDTHS:
                name = analysis.window_name(base, width, True)
                self.assertEqual(arms[name], arms[base] + [f"notices{width}"])
        self.assertEqual(len(set(study.pairs())), len(study.pairs()))

    def test_control_gap_drops_self_and_ineligible_peers(self):
        group = pd.DataFrame({"sector": ["S", "S", "S", "T"], "forecast_date": ["2024-04-25"] * 4})
        gap = analysis.peer_gap(group, pd.Series([.2, .1, .9, .3]), np.array([True, True, False, True]))
        np.testing.assert_allclose(gap, [.1, -.1, .75, np.nan])

    def test_window_choice_ignores_current_and_later_labels(self):
        panel = pd.DataFrame({"target": "test", "fold": ["a", "b", "c"],
                              "fixed": [1., 1., 1.], "actual_fisher_z": [0., 0., 0.]})
        for k in study.WIDTHS:
            panel[f"fixed_w{k:02}"] = [2., 2., 2.]
        panel["fixed_w02"] = [0., 2., 2.]
        choices, _ = analysis.select_past(panel)
        panel.loc[1:, "actual_fisher_z"] = 500.
        different, _ = analysis.select_past(panel)
        self.assertEqual(choices[0]["selected"], "fixed_w02")
        self.assertEqual(choices[0], different[0])
        self.assertEqual(choices[1]["selected"], "fixed")


if __name__ == "__main__":
    unittest.main()
