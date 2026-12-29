import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import matched_spread_rank as rank


PORTFOLIO = {
    "matched": ["day", "night", "combined", "recent", "equal"],
    "gross_per_sector": .02,
}


def group(index):
    day = pd.Timestamp("2020-01-02") + pd.DateOffset(months=6 * index)
    x = np.arange(6, dtype=float)
    return pd.DataFrame({
        "fold": f"fold_{index:02d}", "sector": "s", "stock": list("ABCDEF"),
        "benchmark": "ETF", "forecast_date": day, "end_date": day + pd.Timedelta(days=6),
        "rolling_beta": .5 + .2 * x, "day_beta": 1., "gap_beta": .8, "daily_beta": .9,
        "x": x, "day_target": x * .003, "night_target": -x * .001,
        "actual_return": x * .002,
    })


def scored_group():
    scores = group(3).assign(
        day_raw=[0., 0., 1., 2., 3., 3.], night_raw=[3., 5., 2., 0., 2., 4.],
        combined_weight=.7, recent_weight=.2,
    )
    scores = scores.assign(day_std=scores.day_raw / 3, night_std=scores.night_raw / 5)
    return pd.concat([scores.assign(model=m) for m in "AB"], ignore_index=True)


class CalibrationTests(unittest.TestCase):
    def test_scale_is_rms_of_gaps_and_edge_retains_sign(self):
        valid = pd.concat([group(1), group(2)], ignore_index=True)
        raw = np.r_[np.arange(6), -2 * np.arange(6)]
        scale, edge = rank.validation_stats(valid, raw, "day_target")
        self.assertAlmostEqual(scale, np.sqrt((25 + 100) / 2))
        self.assertAlmostEqual(edge, (5 * .015 - 10 * .015) / (2 * scale))
        self.assertEqual(rank.validation_stats(valid, raw * 0., "night_target"), (0., 0.))

    def test_signed_pooling_precedes_floor_and_shrinkage(self):
        history = [[4., -1.], [-3., 4.]]
        self.assertAlmostEqual(rank.day_weight(history, 0.), .25)
        self.assertAlmostEqual(rank.day_weight(history, .5), .375)
        self.assertEqual(rank.day_weight([[-1., -1.]], 0.), .5)
        self.assertEqual(rank.day_weight([[1., -1.]], .5), .75)
        for invalid, shrink in [([], .5), ([[np.nan, 1.]], 0.), (history, 1.01)]:
            with self.assertRaises(ValueError):
                rank.day_weight(invalid, shrink)

    def test_train_medians_and_validation_scale_without_test_labels(self):
        train, valid = group(1), group(2)
        test = group(3)[rank.ENTRY].assign(x=[np.nan, 20., 30., 40., 50., 60.])

        def fit(frame):
            return rank.fit_vintage(train, valid, frame, ["x"], "pairwise_logit", {"lambda": .1})

        scores, stats = fit(test)
        imputed, _ = fit(test.fillna(2.5))
        pd.testing.assert_frame_equal(scores, imputed)
        self.assertAlmostEqual(stats["day_edge"], .015)
        self.assertAlmostEqual(stats["night_edge"], .005)
        self.assertAlmostEqual(scores.day_std.iloc[-1] - scores.day_std.iloc[0], (60 - 2.5) / 5)
        tied, stats = rank.fit_vintage(train, valid.assign(x=1.), test, ["x"],
                                      "pairwise_logit", {"lambda": .1})
        self.assertEqual(stats["day_scale"], 0.)
        self.assertTrue(tied.day_std.eq(0.).all())

    def test_distinct_lagged_windows_per_model_and_rolling_eviction(self):
        panel = pd.concat([group(i) for i in range(1, 8)], ignore_index=True)
        panel["y"] = -panel.x
        study = {"start": "2020-01-01", "estimator": "pairwise_logit",
                 "first_test": 3, "last_test": 7}
        settings = {"windows": 4, "shrink_to_equal": .5}
        cfg = {"predictors": {"extra": []}, "ranking": {}}
        seen = []

        def vintage(train, valid, test, features, estimator, params):
            self.assertLess(train.end_date.max(), valid.forecast_date.min())
            self.assertLess(valid.end_date.max(), test.forecast_date.min())
            self.assertEqual(set(test), set(rank.ENTRY + features))
            v = int(valid.fold.iloc[0][-2:])
            seen.append((features[0], v))
            d, n = (float(v), 1.) if features == ["x"] else (1., float(v))
            return test[rank.ENTRY], {"day_edge": d, "night_edge": n}

        features = {"A": ["x"], "B": ["y"]}
        with (
            patch.object(rank.data, "features", side_effect=lambda c, e, m: features[m]),
            patch.object(rank, "fit_vintage", side_effect=vintage),
        ):
            _, diag = rank.walk_forward(panel, study, cfg, settings)
            overlap = panel.copy()
            overlap.loc[panel.fold.eq("fold_02"), "end_date"] = group(3).forecast_date.iloc[0]
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                rank.walk_forward(overlap, study, cfg, settings)
        self.assertEqual(seen, [(x, v) for v in range(2, 7) for x in "xy"])
        a, b = (diag[diag.model.eq(m)] for m in "AB")
        self.assertEqual(a.windows.tolist(), [1, 2, 3, 4, 4])
        average = np.array([2., 2.5, 3., 3.5, 4.5])
        np.testing.assert_allclose(a.combined_weight, .25 + .5 * average / (average + 1))
        np.testing.assert_allclose(b.combined_weight, 1. - a.combined_weight)
        np.testing.assert_allclose(a.recent_weight, np.arange(2, 7) / np.arange(3, 8))


class MatchedSelectionTests(unittest.TestCase):
    def test_exact_sector_gross_and_alphabetic_partial_ties(self):
        scores = scored_group().sample(frac=1, random_state=7)
        pairs, signals = rank.select(scores, PORTFOLIO)
        self.assertEqual(len(pairs), 10)
        self.assertTrue(pairs.accepted.all())
        self.assertGreater(pairs.entry_weight.nunique(), 1)
        np.testing.assert_allclose(pairs.entry_weight * (2 + pairs.hedge.abs()), .02)
        day = pairs[pairs.variant.eq("day")].iloc[0]
        self.assertEqual((day.long, day.short), ("E", "A"))
        self.assertAlmostEqual(day.hedge, -.8)
        aligned = scores.set_index(rank.KEYS).sort_index()
        for variant, weight in [("combined", .7), ("equal", .5), ("recent", .2)]:
            result = signals[signals.variant.eq(variant)].set_index(rank.KEYS).sort_index()
            expected = weight * aligned.day_std + (1 - weight) * aligned.night_std
            np.testing.assert_allclose(result.score, expected)

    def test_one_tie_excludes_that_sector_only_for_every_variant_and_model(self):
        first = scored_group()
        other = first.assign(sector="t", benchmark="ETF2")
        first.loc[first.model.eq("B"), "night_raw"] = 0.
        pairs, _ = rank.select(pd.concat([first, other], ignore_index=True), PORTFOLIO)
        self.assertTrue(pairs.accepted.eq(pairs.sector.eq("t")).all())
        self.assertTrue(pairs.loc[~pairs.accepted, "entry_weight"].eq(0.).all())
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            rank.select(pd.concat([first, other[other.model.eq("A")]], ignore_index=True), PORTFOLIO)

    def test_outcomes_are_only_used_for_evaluation(self):
        scores = scored_group()
        entries, forecasts = rank.select(scores, PORTFOLIO)
        no_labels = scores.drop(columns=["day_target", "night_target", "actual_return"])
        for orig, repeated in zip((entries, forecasts), rank.select(no_labels, PORTFOLIO)):
            pd.testing.assert_frame_equal(orig, repeated)
        evaluation = rank.evaluate(forecasts, group(3))
        day = evaluation[evaluation.variant.eq("day")].iloc[0]
        self.assertGreater(day.day_ic, .95)
        self.assertAlmostEqual(day.day_ic, -day.night_ic)
        with self.assertRaisesRegex(ValueError, "Missing"):
            rank.evaluate(forecasts, group(3).iloc[1:])

    def test_archive_comparison_checks_both_keys_and_raw_scores(self):
        scores = scored_group()
        archive = scores.sample(frac=1, random_state=5)
        self.assertEqual(rank.verify_forecasts(scores, archive), 0.)
        for changed in [archive.iloc[1:], archive.assign(stock="other"),
                        archive.assign(day_raw=archive.day_raw + 1e-8),
                        archive.assign(night_raw=archive.night_raw + 1e-8)]:
            with self.assertRaises(AssertionError):
                rank.verify_forecasts(scores, changed)


if __name__ == "__main__":
    unittest.main()
