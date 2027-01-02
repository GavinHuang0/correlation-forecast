"""Projected earnings are isolated from retrospective report diagnostics."""

import unittest

import pandas as pd

from scripts import forecast_reports_audit as audit


class ReportsAuditTests(unittest.TestCase):
    def setUp(self):
        # Report on 2 January projects to 3 April. Simulate a market holiday on 3 April.
        self.days = pd.bdate_range("2023-01-02", "2024-04-30").drop(pd.Timestamp("2023-04-03"))
        self.history = pd.DataFrame({"stock": ["A"], "reported_date": [pd.Timestamp("2023-01-02")]})

    def test_projection_holiday_and_after_close_window(self):
        one = audit.report_windows(self.history, self.days, 1, weeks=13)
        five = audit.report_windows(self.history, self.days, 5, weeks=13)
        projected = self.days.get_loc("2023-04-04")
        self.assertEqual(list(one), [(date, "A") for date in self.days[projected:projected + 2]])
        self.assertEqual(list(five), [(date, "A") for date in self.days[projected - 4:projected + 2]])
        placebo = audit.report_windows(self.history, self.days, 1, weeks=17)
        self.assertEqual(placebo[0][0], pd.Timestamp("2023-05-01"))
        self.assertNotIn(placebo[0], one)
        with self.assertRaisesRegex(ValueError, "Invalid projection"):
            audit.report_windows(self.history, self.days, 1, weeks=0)

    def test_stale_only_zero_for_uncovered_no_realized_input(self):
        dates = pd.date_range("2023-04-04", "2023-04-05")
        daily = pd.MultiIndex.from_product(
            [dates, ["S"], ["A", "B"]], names=audit.news.KEYS
        ).to_frame(index=False)
        daily["benchmark"] = "ETF"
        daily[audit.news.LEXICAL] = 0.
        extra = pd.DataFrame({
            "stock": ["A", "B", "B"],
            "reported_date": pd.to_datetime(["2023-04-04", "2023-04-05", "2023-04-26"]),
        })
        obs = pd.concat([self.history, extra], ignore_index=True)
        raw = audit.features(daily, self.history, self.days, 5)
        changed = audit.features(daily, obs, self.days, 5)
        pd.testing.assert_frame_equal(raw, changed)
        self.assertTrue(raw.loc[raw.stock.eq("A"), "week13"].eq(1).all())
        self.assertTrue(raw.loc[raw.stock.eq("B"), audit.LIVE + audit.SHIFTED].eq(0).all().all())
        self.assertNotIn("reported_date", raw)
        observed = audit.report_windows(obs, self.days, 5, weeks=None)
        self.assertIn((dates[0], "B"), observed)

    def test_sparse_calendar_cannot_violate_sixty_day_floor(self):
        sparse = pd.DatetimeIndex(["2023-01-02", "2023-01-03", "2023-03-28", "2023-03-30",
                                   "2023-04-04", "2023-04-05"])
        with self.assertRaisesRegex(ValueError, "60 days"):
            audit.report_windows(self.history, sparse, 5, weeks=13)


if __name__ == "__main__":
    unittest.main()
