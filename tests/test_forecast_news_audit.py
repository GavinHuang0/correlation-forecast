import unittest

import numpy as np
import pandas as pd

from scripts import forecast_news_audit as news
from scripts import forecast_calendar_audit as calendar


class NewsAuditTest(unittest.TestCase):
    def test_forecast_arms_cannot_replace_identifiers_or_outcomes(self):
        arms = calendar.models((13,), ["dummy"])
        self.assertIn("stock_only", arms)
        self.assertNotIn("stock", arms)
        for key in [*news.contract.PREDICTION_KEYS, "base", "actual_fisher_z", "actual_correlation", "window"]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Reserved forecast columns"):
                news.predict(pd.DataFrame(), "t2_loo", arms={key: ["dummy"]})

    def test_quarter_projection_and_no_future_news(self):
        sessions = pd.bdate_range("2023-01-02", periods=100)
        one = calendar.lag_window(sessions, 1, 13)
        five = calendar.lag_window(sessions, 5, 13)
        # 13 weeks after Jan 2 is Monday Apr 3. Friday Jan 6 lies in
        # the five-day projection but outside the one-day +/-3 day window.
        index = sessions.get_loc("2023-04-03")
        self.assertEqual(one[0][index], 0)
        self.assertEqual(one[1][index], 4)
        self.assertGreaterEqual(five[1][index], 5)
        for weeks in (13, 17, 52, 56):
            _, end = calendar.lag_window(sessions, 5, weeks)
            self.assertTrue((end <= np.arange(len(sessions))).all())
        with self.assertRaisesRegex(ValueError, "before"):
            calendar.lag_window(sessions, 5, 1)

    def test_visibility_buffer_center_and_controls(self):
        panel = pd.MultiIndex.from_product(
            [pd.bdate_range("2023-01-03", periods=21), ["S"], list("ABCDEF")], names=news.KEYS
        ).to_frame(index=False)
        panel["benchmark"] = "ETF"
        panel[list(news.contract.CURRENT_9[:3])] = 0.0
        articles = panel.loc[:2, news.KEYS].assign(
            direct=True, visible=[True, False, True], earnings=True, preview=True,
            aggregation_weight=1.0, selected=[True, True, False], age_hours=[0.25, 1, 2],
        )
        daily = news.features(panel, articles)
        self.assertTrue(np.allclose(daily.groupby(news.DAY)[news.LEXICAL].sum(), 0.0))
        # A is visible but too recent for the buffer. B has only a provider tag.
        # C was not selected and should appear in the uncapped and buffered arms only.
        self.assertGreater(daily.earnings[0], 0)
        self.assertLess(daily.earnings[1], 0)
        self.assertLess(daily.earnings[2], 0)
        self.assertGreater(daily.direct[1], 0)
        self.assertLess(daily.earnings_buffer[0], 0)
        self.assertGreater(daily.earnings_buffer[2], 0)
        self.assertAlmostEqual(daily.preview_wrong[5], daily.preview[0])
        self.assertTrue(daily.preview_lag.iloc[:120].isna().all())
        self.assertAlmostEqual(daily.preview_lag[120], daily.preview[0])
        self.assertEqual(daily.preview[120], 0.0)

    def test_no_test_outcomes_in_fit_and_horizon_purge(self):
        frame = pd.MultiIndex.from_product(
            [[f"fold_{i:02}" for i in range(6, 14)], list("ABCDEF")], names=["fold", "stock"]
        ).to_frame(index=False)
        frame["forecast_date"] = pd.date_range("2022-12-01", periods=8, freq="6MS").repeat(6)
        frame["end_date"] = frame.forecast_date + pd.Timedelta(days=6)
        frame["target"], frame["sector"], frame["benchmark"] = "t2_etf", "S", "ETF"
        rng = np.random.default_rng(315)
        for col in sorted({col for arm in news.ARMS.values() for col in arm}):
            frame[col] = rng.standard_normal(len(frame))
        frame["predicted_fisher_z"] = 0.4
        frame["actual_fisher_z"] = 0.4 + 0.1 * frame.earnings
        frame["actual_correlation"] = np.tanh(frame.actual_fisher_z)
        first = news.predict(frame, "t2_etf")
        self.assertEqual(first.stock.tolist(), list("ABCDEF") * 5)
        np.testing.assert_allclose(first.lexical, first.actual_fisher_z)
        frame.loc[frame.fold.eq("fold_13"), "actual_fisher_z"] += 0.4
        second = news.predict(frame, "t2_etf")
        np.testing.assert_allclose(first.lexical, second.lexical)
        frame.loc[frame.fold.eq("fold_08"), "end_date"] = frame.forecast_date.max()
        with self.assertRaisesRegex(ValueError, "Unmatured"):
            news.predict(frame, "t2_etf")


if __name__ == "__main__":
    unittest.main()
