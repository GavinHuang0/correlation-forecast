"""Cohort locks, holdout boundaries and calendar safety for Experiment 12."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from scripts import hybrid_experiment as experiment
from scripts import hybrid_inputs as inputs


class DesignTest(unittest.TestCase):
    def setUp(self):
        self.spec, self.cfg = inputs.design()

    def test_frozen_benchmarks(self):
        v10 = inputs.v10.load_spec()
        v11, _ = inputs.v11.load_design()
        self.assertEqual(experiment.compare.STOCK_DRAWS, v10["random"])
        self.assertEqual(experiment.compare.SECTOR_DRAWS, v11["random"])
        self.assertEqual(experiment.compare.WINDOWS, v11["windows"])
        self.assertEqual(len(experiment.compare.PRIMARY), 7)
        self.assertEqual(self.cfg["inference"]["block_sessions"], [10, 20])
        self.assertEqual(self.cfg["inference"]["resamples"], 5000)

    def test_roster_and_replay_subset(self):
        with TemporaryDirectory() as tmp, patch.object(inputs, "ROOT", Path(tmp)):
            replay, _ = inputs.cohort(self.spec, "replay")
            future, _ = inputs.cohort(self.spec, "forward")
        self.assertEqual(len(replay), 75)
        self.assertEqual(replay.added.sum(), 25)
        self.assertEqual((replay.added & replay.new_stock).sum(), 22)
        new = replay[replay.new_only]
        self.assertTrue((new.added & new.new_stock).all())
        self.assertEqual(len(new), 20)
        self.assertTrue(new.groupby("sector").size().eq(4).all())
        self.assertEqual(len(set(future.stock) - set(replay.stock)), 6)
        self.assertNotIn("SKHY", set(future.stock))
        self.assertEqual(future.loc[future.stock.eq("TSM"), "filing_rank"].item(), 16)
        self.assertTrue(future.groupby("sector").size().eq(15).all())
        self.assertTrue(future.filed.lt(self.spec["forward"]["warmup"]).all())

    def test_no_early_forward_scoring(self):
        study = self.spec["forward"]
        self.assertFalse(inputs.available(study, date(2027, 6, 30)))
        self.assertTrue(inputs.available(study, date(2027, 7, 1)))
        with patch.object(inputs, "available", return_value=False):
            with self.assertRaisesRegex(ValueError, "unfinished"):
                experiment.evaluate(self.spec, self.cfg, "forward", None, None)

    def test_window_is_flat_at_end_and_does_not_use_an_extra_day(self):
        days = pd.bdate_range("2025-01-01", periods=55)
        study = dict(warmup=str(days[1].date()), start=str(days[21].date()),
                     end=str(days[53].date()), sessions=33, entries=29)
        raw = pd.MultiIndex.from_product([days[1:], range(75)], names=["forecast_date", "stock"])
        rows = raw.to_frame(index=False)
        rows["asof_session"] = days.take(days.get_indexer(rows.forecast_date) - 1)
        for key in [*inputs.v10.models.T2.core_features, "rolling_beta", "persistence_correlation"]:
            rows[key] = .5
        frame, calendar = experiment.window(rows, days, study)
        self.assertEqual(frame.forecast_date.max(), days[49])
        self.assertEqual(calendar.trade_date.max(), days[53])
        self.assertEqual(len(frame), 49 * 75)
        with self.assertRaisesRegex(ValueError, "grid"):
            experiment.window(rows.iloc[1:], days, study)
        rows.loc[2, "asof_session"] = days[1]
        with self.assertRaisesRegex(ValueError, "information date"):
            experiment.window(rows, days, study)


if __name__ == "__main__":
    unittest.main()
