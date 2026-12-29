"""Causal beta and holding-window checks using synthetic adjusted prices."""

import unittest

import numpy as np
import pandas as pd

from scripts.session_hedge_data import _beta, build


class SessionHedgeDataTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2022-01-03", periods=291).delete(283)
        rng = np.random.default_rng(72)
        gap, day = rng.normal(scale=.009, size=(2, len(self.days)))
        self.frames = {}
        for name, base, g, d in [
            ("E", 137, gap, day),
            ("X", 58, 1.6 * gap + .25 * day, .7 * day - .15 * gap),
            ("Y", 74, -.4 * gap, 3.9 * day),
        ]:
            close = base * np.exp((g + d).cumsum())
            self.frames[name] = pd.DataFrame({
                "trade_date": self.days, "symbol": name, "open": close / np.exp(d),
                "close": close,
            })
        self.prices = pd.concat(self.frames.values(), ignore_index=True)
        self.signals = pd.DataFrame({
            "fold": "fold_01", "stock": ["X", "Y"], "benchmark": "E",
            "rolling_beta": [.8, 1.4], "forecast_date": self.days[280],
            "asof_session": self.days[279], "end_date": self.days[284],
            "actual_return": 123.,
        }, index=[7, 9])

    def independently_estimate(self, kind, position):
        def trailing(marks):
            if kind == "day":
                values = np.log(marks.close / marks.open)
            elif kind == "gap":
                values = np.log(marks.open / marks.close.shift(1))
            else:
                values = np.log(marks.close).diff()
            return values.iloc[position-252:position].to_numpy()

        stock = trailing(self.frames["X"])
        etf = trailing(self.frames["E"])
        valid = np.isfinite(stock) & np.isfinite(etf)
        return np.polyfit(etf[valid], stock[valid], 1)[0].clip(0, 3)

    def test_fixed_shares_match_endpoint_target(self):
        panel, paths = build(self.signals, self.prices, self.days, "fixed")
        self.assertTrue(panel.index.equals(self.signals.index))
        for row in panel.itertuples():
            stock, etf = self.frames[row.stock], self.frames["E"]
            expected = (stock.close[284] / stock.open[280] - 1
                        - row.rolling_beta * (etf.close[284] / etf.open[280] - 1))
            self.assertAlmostEqual(row.actual_return, expected)
            self.assertAlmostEqual(row.actual_return, row.day_target + row.night_target)
            path = paths[paths.stock.eq(row.stock)]
            self.assertEqual(path.trade_date.tolist(), self.days[280:285].tolist())
            self.assertEqual(path.night_etf_units.iloc[-1], 0)
            self.assertEqual(path.stock_units.nunique(), 1)
            self.assertEqual(path.day_etf_units.nunique(), 1)
            np.testing.assert_allclose(path.day_etf_units, -row.rolling_beta/etf.open[280])
        self.assertEqual(panel.day_beta.loc[9], 3.)
        self.assertEqual(panel.gap_beta.loc[9], 0.)

    def test_dynamic_pnl_and_share_sizing_by_holding_day(self):
        stock, etf = self.frames["X"], self.frames["E"]
        q = 1 / stock.open[280]
        for hedge in ("daily", "session"):
            panel, paths = build(self.signals, self.prices, self.days, hedge)
            day_pnl = gap_pnl = 0.
            for j in range(280, 285):
                path = paths.iloc[j-280]
                b = self.independently_estimate("day" if hedge == "session" else "daily", j)
                u = -b / etf.open[j] if j == 280 else -b*q*stock.close[j-1] / etf.close[j-1]
                self.assertAlmostEqual(path.day_etf_units, u)
                day_pnl += q*(stock.close[j]-stock.open[j]) + u*(etf.close[j]-etf.open[j])
                if j == 284:
                    self.assertEqual(path.night_etf_units, 0.)
                    break
                if hedge == "session":
                    b = self.independently_estimate("gap", j)
                    u = -b*q*stock.open[j] / etf.open[j]
                self.assertAlmostEqual(path.night_etf_units, u)
                gap_pnl += q*(stock.open[j+1]-stock.close[j]) + u*(etf.open[j+1]-etf.close[j])
            self.assertAlmostEqual(panel.day_target.loc[7], day_pnl)
            self.assertAlmostEqual(panel.night_target.loc[7], gap_pnl)

    def test_lagged_gap_features_and_causal_resets(self):
        stock = self.frames["X"]
        panel, path = build(self.signals, self.prices, self.days, "session")
        gaps = np.log(stock.open / stock.close.shift(1)).iloc[:280]
        self.assertAlmostEqual(panel.gap_lag1.loc[7], gaps.iloc[-1])
        self.assertAlmostEqual(panel.gap_5.loc[7], gaps.tail(5).sum())
        self.assertAlmostEqual(panel.gap_vol21.loc[7], gaps.tail(21).std())
        altered = self.prices.copy()
        # Changing entry close must not change either entry-day hedge.
        altered.loc[altered.trade_date.eq(self.days[280]), "close"] *= 1.12
        changed, new_path = build(self.signals, altered, self.days, "session")
        features = ["day_beta", "gap_beta", "daily_beta", "gap_lag1", "gap_5", "gap_vol21"]
        pd.testing.assert_frame_equal(panel[features], changed[features])
        pd.testing.assert_series_equal(path.iloc[0], new_path.iloc[0])
        # The second day's opening order is set before the opening price.
        altered = self.prices.copy()
        altered.loc[altered.trade_date.eq(self.days[281]) & altered.symbol.eq("E"), "open"] *= .9
        _, other = build(self.signals, altered, self.days, "session")
        self.assertEqual(path.day_etf_units.iloc[1], other.day_etf_units.iloc[1])
        self.assertNotAlmostEqual(path.night_etf_units.iloc[1], other.night_etf_units.iloc[1])

    def test_sparse_trailing_history_keeps_calendar_and_paired_variance(self):
        self.frames["X"].loc[277, ["open", "close"]] = np.nan
        prices = self.prices[~(self.prices.symbol.eq("X") & self.prices.trade_date.eq(self.days[277]))]
        panel, _ = build(self.signals, prices, self.days, "daily")
        self.assertTrue(np.isnan(panel.gap_5.loc[7]))
        self.assertTrue(np.isnan(panel.gap_vol21.loc[7]))
        for kind in ("daily", "day", "gap"):
            self.assertAlmostEqual(panel.loc[7, kind+"_beta"], self.independently_estimate(kind, 280))
        xs = pd.DataFrame({"x": np.arange(127.)})
        beta = _beta(xs, xs)
        self.assertTrue(beta.iloc[:126].isna().all().all())
        self.assertAlmostEqual(beta.iloc[126, 0], 1.)

    def test_reject_bad_inputs(self):
        for panel, prices, mode in [
            (self.signals.assign(asof_session=self.days[280]), self.prices, "daily"),
            (self.signals.assign(end_date=self.days[285]), self.prices, "fixed"),
            (self.signals, self.prices, "unknown"),
            (self.signals, self.prices.drop(282), "session"),
            (self.signals, self.prices.drop(280), "fixed"),
            (pd.concat([self.signals]*2), self.prices, "fixed"),
        ]:
            with self.assertRaises(ValueError):
                build(panel, prices, self.days, mode)


if __name__ == "__main__":
    unittest.main()
