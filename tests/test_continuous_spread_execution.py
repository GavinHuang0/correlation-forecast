import unittest

import numpy as np
import pandas as pd

from scripts.continuous_spread_execution import execute


class ContinuousExecutionTests(unittest.TestCase):
    def setUp(self):
        # The first gap crosses a holiday weekend.
        self.days = pd.bdate_range("2025-01-17", periods=12).delete(1)
        self.calendar = pd.DataFrame({"fold": "f1", "trade_date": self.days})
        self.prices = pd.DataFrame({
            "symbol": "S", "trade_date": self.days,
            "open": [100, 104, 98, 110, 90, 95, 95, 93, 98, 99, 100],
            "close": [102, 100, 108, 90, 91, 96, 96, 97, 97, 100, 99],
        })
        self.order = pd.DataFrame({
            "fold": ["f1"], "forecast_date": self.days[:1], "symbol": "S", "weight": .2,
        })

    def test_fixed_shares_include_gaps_and_exit_turnover_at_realized_close(self):
        daily, pos = execute(self.order, self.prices, self.days, self.calendar)
        np.testing.assert_allclose(pos.overnight_return, [0, .004, -.004, .004, 0])
        np.testing.assert_allclose(pos.intraday_return, [.004, -.008, .020, -.040, .002])
        np.testing.assert_allclose(pos.weight, [.2, .208, .196, .220, .180])
        np.testing.assert_allclose(pos.trade_close, [0, 0, 0, 0, -.182])
        np.testing.assert_allclose(daily.gross_return[:5], [.004, -.004, .016, -.036, .002])
        np.testing.assert_allclose(daily.turnover[:5], [.2, 0, 0, 0, .182])
        np.testing.assert_allclose(daily.gross_exposure, daily.max_abs_weight)
        self.assertAlmostEqual(daily.gross_return.sum(), .2 * (91 / 100 - 1))
        self.assertEqual(daily.short_dollar_days.sum(), 0)
        self.assertTrue((daily.iloc[5:, 2:] == 0).all().all())

    def test_short_is_charged_calendar_days_at_close_until_exit(self):
        daily, _ = execute(self.order.assign(weight=-.2), self.prices, self.days, self.calendar)
        np.testing.assert_allclose(daily.short_dollar_days[:5], [.204 * 4, .2, .216, .18, 0])
        self.assertAlmostEqual(daily.gross_return.sum(), .018)

    def test_overlapping_opposite_shares_cancel_borrow_and_intraday_moves(self):
        orders = pd.concat([
            self.order, self.order.assign(forecast_date=self.days[1], weight=-.208)
        ])
        daily, pos = execute(orders, self.prices, self.days, self.calendar)
        self.assertEqual(len(pos), 6)
        np.testing.assert_allclose(daily.gross_exposure[:6], [.2, 0, 0, 0, 0, .19])
        np.testing.assert_allclose(daily.short_dollar_days[:6], [0, 0, 0, 0, .182 * 3, 0])
        np.testing.assert_allclose(pos.gross_return, [.004, .004, 0, 0, 0, -.01])
        np.testing.assert_allclose(pos.turnover, [.2, .208, 0, 0, .182, .192])

    def test_same_day_open_and_close_do_not_net_and_hedge_exposure_is_separate(self):
        orders = pd.concat([
            self.order, self.order.assign(forecast_date=self.days[4], weight=.182),
            self.order.assign(symbol="E", weight=-.1),
        ])
        prices = pd.concat([self.prices, self.prices.assign(symbol="E", open=10., close=10.)])
        daily, pos = execute(orders, prices, self.days, self.calendar)
        self.assertFalse(pos.duplicated(["fold", "trade_date", "symbol"]).any())
        self.assertAlmostEqual(daily.turnover[4], .182 + .182 + .1)
        self.assertAlmostEqual(daily.gross_exposure[4], .18 + .182 + .1)
        self.assertAlmostEqual(daily.max_abs_weight[4], .18 + .182)
        self.assertAlmostEqual(daily.gross_return.sum(), -.018 + .182 * (97 / 90 - 1))

    def test_idle_dates_and_folds(self):
        cal = self.calendar.copy()
        cal.loc[5:, "fold"] = "f2"
        orders = self.order.assign(forecast_date=self.days[6], fold="f2")
        daily, _ = execute(orders, self.prices, self.days, cal.iloc[::-1])
        self.assertEqual(list(daily.trade_date), list(self.days))
        self.assertTrue((daily.iloc[:6, 2:] == 0).all().all())
        cash, positions = execute(pd.DataFrame(), pd.DataFrame(), self.days, cal)
        self.assertTrue(positions.empty)
        self.assertEqual(len(cash), len(self.days))
        self.assertTrue((cash.iloc[:, 2:] == 0).all().all())

    def test_invalid_calendar_and_cross_fold_positions(self):
        cal = self.calendar.copy()
        cal.loc[4:, "fold"] = "f2"
        with self.assertRaisesRegex(ValueError, "crosses"):
            execute(self.order, self.prices, self.days, cal)
        with self.assertRaisesRegex(ValueError, "omits"):
            execute(self.order, self.prices, self.days, cal.drop(2))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            execute(self.order, self.prices, self.days, pd.concat([cal, cal.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            execute(self.order.assign(forecast_date=self.days[-4]), self.prices, self.days, cal)
        with self.assertRaisesRegex(ValueError, "unique"):
            execute(self.order, self.prices, self.days[::-1], self.calendar)

    def test_reject_missing_partial_or_duplicate_inputs(self):
        for orders, prices, reason in [
            (self.order, self.prices.drop(2), "Missing"),
            (self.order, self.prices.assign(open=0.), "invalid"),
            (self.order, self.prices.assign(close=np.nan), "Missing"),
            (self.order, pd.concat([self.prices] * 2), "Duplicate symbol"),
            (pd.concat([self.order] * 2), self.prices, "Duplicate orders"),
            (self.order.assign(weight=np.inf), self.prices, "nonfinite"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                execute(orders, prices, self.days, self.calendar)


if __name__ == "__main__":
    unittest.main()
