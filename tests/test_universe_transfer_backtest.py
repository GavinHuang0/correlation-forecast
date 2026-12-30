import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import session_hedge_data as hedges
from scripts import universe_transfer_backtest as backtest
from scripts import stock_benchmark_experiment as v9


CFG = {
    "screen": {"cost_bps_per_side": 2, "borrow_rate": .01},
    "portfolio": {"annualization": 252, "borrow_grid": [.01], "cost_grid_bps": [2, 5]},
    "inference": {"seed": 1729, "block_sessions": [10, 20], "resamples": 25},
}
SETTINGS = {"paths": 12, "seed": 102026}


class UniverseTransferBacktestTests(unittest.TestCase):
    """All prices and selections are synthetic, with a weekend, holiday and overlapping trades."""

    @classmethod
    def setUpClass(cls):
        cls.sessions = pd.bdate_range("2023-03-01", periods=33).delete(11)
        cls.days = pd.DataFrame({"fold": "evaluation", "trade_date": cls.sessions[7:]})
        sectors = list("abcde")
        dates = cls.days.trade_date.iloc[:-4]
        names = [f"{x}{n}" for x in sectors for n in range(10)]
        symbols = names + ["etf" + x for x in sectors]
        rng = np.random.default_rng(55)
        cls.prices = pd.DataFrame([
            dict(symbol=symbol, trade_date=d, open=50 + i + rng.uniform(), close=50 + i + rng.uniform())
            for d in cls.sessions for i, symbol in enumerate(symbols)
        ])
        raw = pd.DataFrame([
            dict(fold="evaluation", stock=x, sector=x[0], benchmark="etf" + x[0],
                 forecast_date=d, asof_session=cls.sessions[i + 6], rolling_beta=rng.uniform(.2, 1.3))
            for i, d in enumerate(dates) for x in names
        ])
        cls.panel, cls.paths = hedges.build(raw, cls.prices, cls.sessions, "fixed")
        cls.universe = backtest.signals(cls.panel, cls.prices, cls.sessions, cls.days, 10)
        cls.pairs = pd.DataFrame([
            dict(fold="evaluation", model=m, sector=x, benchmark="etf" + x, forecast_date=d,
                 long=x + str((i + a) % 10), short=x + str((i + a + 1) % 10),
                 rank_net=1 + (i + j + a) % 5)
            for a, m in enumerate("AB") for i, d in enumerate(dates) for j, x in enumerate(sectors)
        ])
        beta = cls.panel.set_index(["forecast_date", "stock"]).rolling_beta
        cls.pairs["gross_factor"] = [
            2 + abs(beta[p.forecast_date, p.short] - beta[p.forecast_date, p.long])
            for p in cls.pairs.itertuples()
        ]
        cls.pairs["size_net"] = np.where(cls.pairs.rank_net <= 3, .1 / 3 / cls.pairs.gross_factor, 0.)
        cls.schedules = backtest.rules.schedules(cls.pairs, .02)

    def test_lagged_signal_and_membership_checks(self):
        first = self.days.trade_date.iloc[0]
        prices = self.prices.copy()
        prices.loc[prices.trade_date >= first, ["open", "close"]] *= 3
        new = backtest.signals(self.panel, prices, self.sessions, self.days, 10)
        head = self.universe[self.universe.forecast_date.eq(first)]
        pd.testing.assert_frame_equal(head, new.iloc[:len(head)])
        self.assertEqual(len(head), 50)
        with self.assertRaisesRegex(ValueError, "complete"):
            backtest.signals(self.panel.iloc[1:], self.prices, self.sessions, self.days, 10)
        with self.assertRaisesRegex(ValueError, "cutoff"):
            backtest.signals(self.panel.assign(asof_session=self.panel.forecast_date),
                             self.prices, self.sessions, self.days, 10)
        picks = backtest.simple_pairs(self.universe)
        self.assertTrue(picks["momentum"].short.equals(picks["reversal"].long))

    def test_all_ninety_pairs_and_reproducible_permutations(self):
        long, short = backtest._slots(np.arange(90), 10)
        self.assertEqual(set(zip(long, short)), {(i, j) for i in range(10) for j in range(10) if i != j})
        template = self.pairs[self.pairs.model.eq("A")]
        a, b = backtest.draw(self.universe, SETTINGS, 10, template)
        self.assertFalse((a == b).any())
        np.testing.assert_array_equal(a[5:], b[:-5])
        np.testing.assert_array_equal(a[50:], a[:-50])
        x, y = backtest.draw(self.universe, SETTINGS, 10, template.iloc[::-1])
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b, y)

    def test_independent_replay_and_common_draws_across_schedules(self):
        draws = backtest.draw(self.universe, SETTINGS, 10)
        orders = {}
        for name, allocation in self.schedules.items():
            sample, sim = backtest.simulate(self.universe, allocation, draws, self.prices,
                                            self.sessions, self.days, CFG, 10)
            orders[name] = sample.set_index(backtest.SLOT)
            replay, _ = v9.execute(sample, self.panel, self.paths, self.prices, self.sessions, self.days, CFG)
            for field, values in sim.items():
                np.testing.assert_allclose(replay[field], values[0], atol=1e-13, rtol=0.)
            np.testing.assert_allclose(sim["gross_exposure"][:, 0], .1)
            np.testing.assert_allclose(sim["short_dollar_days"][:, -1], 0.)
        for key in ("A_sectors", "B_sectors"):
            pd.testing.assert_frame_equal(orders[key][["long", "short", "hedge"]],
                                          orders["all"].loc[orders[key].index, ["long", "short", "hedge"]])

    def test_complete_holdout_comparisons_for_fixed_schedules(self):
        with tempfile.TemporaryDirectory() as temp:
            checks, tables = backtest.run(self.panel, self.paths, self.prices, self.sessions, self.days,
                                          CFG, self.pairs, SETTINGS, temp)
            self.assertEqual(len(tables["overview"]), 12)
            for key in self.schedules:
                self.assertLess(checks[key]["max_permutation_A_replay_error"], 1e-12)
                self.assertLess(checks[key]["max_permutation_B_replay_error"], 1e-12)
                self.assertLess(checks[key]["max_random_replay_error"], 1e-12)
                daily = pd.read_parquet(Path(temp) / f"{key}_daily.parquet")
                annual = (daily.groupby("variant").net_return.mean() * 252).to_dict()
                annual["zero"] = 0.
                tests = tables["comparisons"]
                subset = tests[tests.schedule.eq(key)]
                self.assertEqual(len(subset), 32)
                for row in subset.itertuples():
                    base = "permutation_" + row.candidate if row.base == "permutation" else row.base
                    self.assertAlmostEqual(row.estimate, annual[row.candidate] - annual[base])
                grid = tables["portfolio"]
                grid = grid[grid.schedule.eq(key) & grid.fold.eq("pooled")].set_index("variant")
                basic = grid[grid.cost_bps.eq(2)]
                stress = grid[grid.cost_bps.eq(5)]
                np.testing.assert_allclose(basic.annualized_net - stress.annualized_net,
                                           .0003 * basic.annualized_turnover)


if __name__ == "__main__":
    unittest.main()
