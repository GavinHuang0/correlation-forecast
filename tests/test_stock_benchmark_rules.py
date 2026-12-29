import unittest

import numpy as np
import pandas as pd

from scripts import stock_benchmark_rules as rules
from scripts.sector_selection_random import simulate


class BenchmarkRuleTests(unittest.TestCase):
    def setUp(self):
        # Twenty historical sessions, with a holiday, then five held and one unused.
        self.dates = pd.bdate_range("2025-01-02", periods=27).delete(12)
        self.settings = {"main": 5, "additional": 20}
        self.universe = pd.DataFrame({
            "fold": "test", "forecast_date": self.dates[20], "asof_session": self.dates[19],
            "sector": "s", "benchmark": "ETF", "stock": list("ABCDEF"),
            "rolling_beta": [.5, 1., 1., 1., 1., 1.5],
            "return_divergence": [0., .3, -.2, 0., 0., 0.],
        })
        marks = pd.DataFrame(100., index=self.dates, columns=[*list("ABCDEF"), "ETF"])
        opens, closes = marks.copy(), marks.copy()
        opens.loc[self.dates[0], "A"] = 50.
        closes.loc[self.dates[19], ["A", "F", "ETF"]] = [130., 90., 110.]
        opens.loc[self.dates[20], ["A", "F", "ETF"]] = [200., 150., 250.]
        closes.loc[self.dates[24], ["A", "F", "ETF"]] = [220., 120., 300.]
        closes.loc[self.dates[25], "A"] = 900.
        self.prices = pd.concat({"open": opens.stack(), "close": closes.stack()}, axis=1)
        self.prices.index.names = ["trade_date", "symbol"]
        self.prices = self.prices.reset_index()
        self.schedule = self.universe[rules.SLOT].iloc[:1].assign(budget=.06)

    def signals(self):
        return rules.signals(self.universe, self.prices, self.dates, self.settings)

    def test_lagged_window_uses_only_completed_session_endpoints(self):
        expected = self.signals()
        a, f = expected.iloc[0], expected.iloc[5]
        self.assertAlmostEqual(a.recent_spread, .30 - .5 * .10)
        self.assertAlmostEqual(a.longer_spread, 1.60 - .5 * .10)
        self.assertAlmostEqual(f.recent_spread, -.10 - 1.5 * .10)
        self.prices.loc[self.prices.trade_date.ge(self.dates[20]), ["open", "close"]] = 800.
        self.universe["actual_return"] = np.arange(6) * 100.
        pd.testing.assert_frame_equal(self.signals(), expected)

    def test_intraday_divergence_sign_and_tie_breaking(self):
        data = self.signals()
        choices = rules.simple_pairs(data, "intraday_spread")
        self.assertEqual(choices["reversal"][["long", "short"]].values.tolist(), [["B", "C"]])
        tied = data.assign(recent_spread=[3., 3., -2., -2., 1., 0.]).iloc[::-1]
        choices = rules.simple_pairs(tied, "recent_spread")
        self.assertEqual(choices["momentum"][["long", "short"]].values.tolist(), [["A", "C"]])
        self.assertEqual(choices["reversal"][["long", "short"]].values.tolist(), [["C", "A"]])
        for value in (0., np.inf):
            with self.assertRaises(ValueError):
                rules.simple_pairs(data.assign(recent_spread=value), "recent_spread")

    def test_changed_stocks_keep_matching_gross_and_recompute_hedge(self):
        data = self.signals()
        choices = rules.simple_pairs(data, "recent_spread")
        replacement = choices["momentum"].assign(long="C", short="D")
        for choice, hedge in [(choices["momentum"], 1.), (choices["reversal"], -1.),
                              (replacement, 0.)]:
            trade = rules.size(self.schedule, choice, data).iloc[0]
            self.assertAlmostEqual(trade.hedge, hedge)
            self.assertAlmostEqual(trade.entry_weight, .06 / (2 + abs(hedge)))
            self.assertAlmostEqual(trade.gross_factor * trade.entry_weight, .06)

    def test_reversed_trades_have_opposite_continuous_pnl_and_same_turnover(self):
        data = self.signals()
        calendar = pd.DataFrame({"fold": "test", "trade_date": self.dates[20:]})
        cfg = {"screen": {"cost_bps_per_side": 2, "borrow_rate": .01}}
        observed = {}
        for strategy, picks in rules.simple_pairs(data, "recent_spread").items():
            trades = rules.size(self.schedule, picks, data)
            observed[strategy] = simulate(trades, trades.entry_weight.to_numpy()[None],
                                          self.prices, self.dates, calendar, cfg)
        mom, rev = observed["momentum"], observed["reversal"]
        self.assertAlmostEqual(mom["gross_return"].sum(), .02 * (.1 + .2 + .2))
        np.testing.assert_allclose(mom["turnover"][0], [.06, 0., 0., 0., .062, 0.])
        np.testing.assert_allclose(mom["gross_return"], -rev["gross_return"], atol=1e-14)
        np.testing.assert_allclose(mom["turnover"], rev["turnover"])
        self.assertAlmostEqual(mom["trading_cost"].sum(), .122 * .0002)
        self.assertNotEqual(mom["borrow_cost"].sum(), rev["borrow_cost"].sum())

    def test_reject_stale_or_incomplete_data(self):
        for frame in (self.universe.assign(asof_session=self.dates[20]),
                      self.universe.assign(asof_session=self.dates[18]), self.universe.iloc[:-1]):
            with self.assertRaises(ValueError):
                rules.signals(frame, self.prices, self.dates, self.settings)
        self.settings["additional"] = 21
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            self.signals()
        self.settings["additional"] = 20
        self.prices.loc[self.prices.trade_date.eq(self.dates[15]), "open"] = 0.
        with self.assertRaisesRegex(ValueError, "endpoint"):
            self.signals()

    def test_reject_unmatched_schedules_and_bad_legs(self):
        choice = self.schedule[rules.SLOT].assign(long="A", short="B")
        for invalid in (choice.assign(short="A"), choice.assign(benchmark="other"),
                        choice.assign(sector="other"), choice.assign(long="unknown")):
            with self.assertRaises(ValueError):
                rules.size(self.schedule, invalid, self.universe)
        for invalid in (self.schedule.assign(budget=0.), self.schedule.assign(budget=np.inf),
                        pd.concat([self.schedule, self.schedule])):
            with self.assertRaises(ValueError):
                rules.size(invalid, choice, self.universe)

    def test_sector_schedules_match_daily_gross_on_full_and_sparse_dates(self):
        rows = []
        for model in "AB":
            for date, n in zip(self.dates[20:22], (5, 2)):
                for i in range(n):
                    rank = i + 1 if model == "A" else n - i
                    amount = .02 * n / min(3, n) if rank <= 3 else 0.
                    rows.append(dict(fold="test", forecast_date=date, sector=str(i), model=model,
                                     benchmark=f"ETF{i}", rank_net=rank, gross_factor=2.5,
                                     size_net=amount / 2.5))
        archive = pd.DataFrame(rows).sample(frac=1., random_state=1)
        schedules = rules.schedules(archive, .02)
        self.assertEqual(schedules["A_sectors"].sector.tolist(), list("01201"))
        self.assertEqual(schedules["B_sectors"].sector.tolist(), list("23401"))
        self.assertEqual(len(schedules["all"]), 7)
        for schedule in schedules.values():
            np.testing.assert_allclose(schedule.groupby("forecast_date").budget.sum(), [.10, .04])
        with self.assertRaisesRegex(ValueError, "ranks"):
            rules.schedules(archive.assign(size_net=.01), .02)
        with self.assertRaises(AssertionError):
            rules.schedules(archive.assign(gross_factor=3.), .02)


if __name__ == "__main__":
    unittest.main()
