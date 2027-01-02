"""Regression tests for prospective guard construction and paired loss scoring."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import protected_calibration as study, protected_scores as score


class ProtectionTests(unittest.TestCase):
    def test_end_of_archive_keeps_distances_to_subsequent_projections(self):
        grid = pd.bdate_range("2023-01-02", "2024-06-28")
        future = pd.bdate_range("2024-07-01", periods=60)
        reports = pd.DataFrame(dict(stock=["near", "far", "later"],
                                    reported_date=[future[2]-pd.Timedelta(weeks=13),
                                                   future[29]-pd.Timedelta(weeks=13), future[1]]))
        for h in (1, 5):
            # Only compare starts whose entire target exists on both grids.
            last = len(grid)-h+1
            keys = pd.MultiIndex.from_product([grid[last-5:last], reports.stock])
            short = study.projections(keys, grid, reports, h, 5)
            longer = study.projections(keys, grid.append(future), reports, h, 5)
            np.testing.assert_array_equal(short, longer)
            self.assertFalse(short[keys.get_level_values(1) != "near"].any())
            self.assertTrue(short[keys.get_level_values(1) == "near"].any())

    def test_forecast_window_and_after_close_limits(self):
        grid = pd.bdate_range("2023-01-02", periods=200)
        projected = grid[100]
        reports = pd.DataFrame(dict(stock=["A"], reported_date=[projected-pd.Timedelta(weeks=13)]))
        keys = pd.MultiIndex.from_product([grid, ["A", "B"]])
        for h in (1, 5):
            flags = study.projections(keys, grid, reports, h, 5)
            self.assertEqual(set(keys[flags]), {(d,"A") for d in grid[100-5-h+1:107]})
        with self.assertRaises(ValueError):
            study.projections(keys, grid, reports, 3, 5)

    def test_protection_does_not_use_labels(self):
        p = pd.DataFrame(dict(event=[True, False, False, False, False],
                              own=[True, True, False, False, False],
                              uncertain=[False, False, True, False, False],
                              week_uncertain=False,
                              buffered=[True, True, True, False, False],
                              extended=[True, True, True, True, False],
                              sector_guard=True, anchor_joint=1., actual_fisher_z=-5.))
        args = [np.full(5, k) for k in (2., 3., 4.)]
        out = study.protect_predictions(p, *args)
        np.testing.assert_array_equal(out["guard"], [1,1,2,2,2])
        np.testing.assert_array_equal(out["quiet_fit"], [1,1,4,4,4])
        np.testing.assert_array_equal(out["buffer"], [1,1,1,2,2])
        np.testing.assert_array_equal(out["release"], [1,2,1,2,2])
        np.testing.assert_array_equal(out["extended"], [1,1,1,1,2])
        np.testing.assert_array_equal(out["sector"], np.ones(5))
        p["actual_fisher_z"] = 100.
        p["actual_event"] = ~p.event
        for k, v in study.protect_predictions(p, *args).items():
            np.testing.assert_array_equal(v, out[k])

    def test_ordinary_fit_ignores_flagged_history_and_current_outcomes(self):
        days = pd.bdate_range("2024-01-02", periods=3)
        df = pd.DataFrame(dict(fold=np.repeat(["a", "b", "c"], 30), forecast_date=days.repeat(30),
                               end_date=days.repeat(30), target="t1_etf", actual_fisher_z=.75))
        x = pd.DataFrame(dict(constant=1., notices2=0.), index=df.index)
        anchor = pd.Series(.3, index=df.index)
        mask = pd.Series((df.index % 3)==0)
        states = pd.DataFrame(dict(position=np.arange(3), vix=15., realized=.01, vix_stale=15.,
                                   realized_stale=.01), index=days)
        with patch.object(study.cal, "TEST", ["c"]), patch.object(study.cal, "_design",
                return_value=(None, {"joint": list(x)})), patch.object(study, "INDEX", ["forecast_date"]):
            df.loc[mask | df.fold.eq("c"), "actual_fisher_z"] = -150.
            pred, audit = study.quiet_fit(df, x, anchor, mask, states, 1)
            np.testing.assert_allclose(pred[list(study.RULES)], .75)
            self.assertEqual(audit[0]["ordinary_train"], 40)
            df.loc[0, "end_date"] = days[-1]
            with self.assertRaisesRegex(ValueError, "Immature"):
                study.quiet_fit(df, x, anchor, mask, states, 1)


class PairedScoreTests(unittest.TestCase):
    def test_subset_keeps_zero_event_days_and_pairs_stocks(self):
        err = np.ones((90, 2))
        err[:, 1] = 2.
        mask = np.zeros(90, dtype=bool)
        mask[[1, 8, 80]] = True
        daily = score.grouped_loss(err, mask)
        np.testing.assert_array_equal(daily, [[2,8], [0,0], [1,4]])
        with self.assertRaises(ValueError):
            score.grouped_loss(err, mask[1:])

    def test_gain_is_pooled_and_identical_forecasts_tie(self):
        base = np.arange(1, 11, dtype=float)
        daily = np.column_stack([base, base, np.ones(len(base))])
        draws = daily[np.arange(50).reshape(5, 10) % 10].sum(axis=1)
        stats = score.paired(daily, (2,)*5, draws, draws, [0,0])
        self.assertAlmostEqual(stats["gain"][1], 100*(1-10/55))
        for key in ["lo", "hi", "wins", "gain", "family_lo", "family_hi"]:
            self.assertAlmostEqual(stats[key][0], 0.)
        self.assertEqual(stats["wins"][1], 5)
