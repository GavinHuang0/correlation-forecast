from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scripts.spread_return_portfolio import backtest


class SpreadReturnPortfolioTests(unittest.TestCase):
    def setUp(self) -> None:
        # Skip a weekday to distinguish official sessions from business days.
        self.sessions = pd.bdate_range("2025-01-02", periods=15).delete(3)
        self.signals = pd.DataFrame(
            {
                "fold": "test_1",
                "forecast_date": self.sessions[0],
                "model": "A",
                "sector": "S",
                "stock": ["B", "A", "D", "C"],
                "benchmark": "ETF",
                "rolling_beta": [0.5, 1.5, 0.5, 1.0],
                "predicted_return": [0.03, 0.03, -0.02, -0.02],
            }
        )
        self.assets = pd.DataFrame({"trade_date": self.sessions}).merge(
            pd.DataFrame(
                {
                    "symbol": ["A", "B", "C", "D", "ETF"],
                    "rth_simple_return": [0.02, 0.01, -0.01, 0.01, 0.03],
                }
            ),
            how="cross",
        )

    def test_ties_hedge_and_daily_returns(self) -> None:
        daily, positions = backtest(self.signals, self.assets, self.sessions)
        self.assertEqual(daily["trade_date"].tolist(), self.sessions[:5].tolist())
        weights = positions.pivot(index="trade_date", columns="symbol", values="weight")
        self.assertEqual(list(weights), ["A", "C", "ETF"])
        np.testing.assert_allclose(weights.to_numpy(), [[0.02, -0.02, -0.01]] * 5)
        np.testing.assert_allclose(daily["gross_return"], 0.0003)
        np.testing.assert_allclose(daily["gross_exposure"], 0.05)
        np.testing.assert_allclose(daily["max_abs_weight"], 0.02)
        np.testing.assert_allclose(daily["turnover"], 0.10)

    def test_models_are_separate_and_overlap_nets_before_turnover(self) -> None:
        a = self.signals
        b = a.assign(model="B")
        signals = pd.concat(
            [
                a,
                b,
                a.assign(forecast_date=self.sessions[1], predicted_return=-a.predicted_return),
                b.assign(forecast_date=self.sessions[1]),
            ]
        )
        daily, positions = backtest(signals, self.assets, self.sessions)
        self.assertFalse(positions.duplicated(["fold", "trade_date", "model", "symbol"]).any())
        daily_a = daily[daily.model.eq("A")]
        daily_b = daily[daily.model.eq("B")]
        np.testing.assert_allclose(daily_a.turnover, [0.10, 0, 0, 0, 0, 0.10])
        np.testing.assert_allclose(daily_a.gross_return, [0.0003, 0, 0, 0, 0, -0.0003])
        np.testing.assert_allclose(daily_b.turnover, [0.10, 0.20, 0.20, 0.20, 0.20, 0.10])
        self.assertEqual(positions[positions.model.eq("A")].trade_date.nunique(), 2)

    def test_all_tied_and_singleton_sectors_stay_in_cash(self) -> None:
        signals = self.signals.assign(predicted_return=0.01, sector=["X", "Y", "X", "X"])
        daily, positions = backtest(signals, self.assets.iloc[:0], self.sessions)
        self.assertTrue(positions.empty)
        self.assertEqual(len(daily), 5)
        np.testing.assert_allclose(daily[["gross_return", "turnover", "max_abs_weight"]], 0)

    def test_scale_stocks_and_hedges_together_to_cap_gross(self) -> None:
        signals = pd.concat(
            [
                self.signals.assign(
                    stock=self.signals.stock + str(i), sector=str(i), benchmark=f"E{i}"
                )
                for i in range(5)
            ]
        )
        assets = pd.concat(
            [
                self.assets.assign(
                    symbol=(self.assets.symbol + str(i)).replace({f"ETF{i}": f"E{i}"})
                )
                for i in range(5)
            ]
        )
        daily, positions = backtest(signals, assets, self.sessions)
        np.testing.assert_allclose(daily.gross_exposure, 0.20)
        np.testing.assert_allclose(daily.max_abs_weight, 0.016)
        np.testing.assert_allclose(positions.loc[positions.symbol.eq("E1"), "weight"], -0.008)

    def test_cash_gap_and_nonoverlapping_folds(self) -> None:
        signals = pd.concat(
            [
                self.signals,
                self.signals.assign(forecast_date=self.sessions[6]),
            ]
        )
        daily, _ = backtest(signals, self.assets, self.sessions)
        self.assertEqual(len(daily), 11)
        self.assertEqual(daily.iloc[5].gross_exposure, 0.0)
        signals.loc[signals.forecast_date.eq(self.sessions[6]), "fold"] = "test_2"
        daily, _ = backtest(signals, self.assets, self.sessions)
        self.assertEqual(len(daily), 10)
        self.assertEqual(daily.groupby("fold").size().tolist(), [5, 5])

    def test_reject_overlapping_or_partial_holding_windows(self) -> None:
        signals = pd.concat(
            [
                self.signals,
                self.signals.assign(forecast_date=self.sessions[4], fold="test_2"),
            ]
        )
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            backtest(signals, self.assets, self.sessions)
        with self.assertRaisesRegex(ValueError, "extends beyond"):
            backtest(self.signals, self.assets, self.sessions[:4])
        with self.assertRaisesRegex(ValueError, "missing from official"):
            backtest(self.signals, self.assets, self.sessions[1:])

    def test_reject_duplicate_keys_and_missing_traded_returns(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate stock"):
            backtest(pd.concat([self.signals] * 2), self.assets, self.sessions)
        with self.assertRaisesRegex(ValueError, "Duplicate asset"):
            backtest(self.signals, pd.concat([self.assets] * 2), self.sessions)
        with self.assertRaisesRegex(ValueError, "Missing or nonfinite returns"):
            backtest(self.signals, self.assets.iloc[1:], self.sessions)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            backtest(self.signals.assign(rolling_beta=np.inf), self.assets, self.sessions)


if __name__ == "____main__":
    unittest.main()
