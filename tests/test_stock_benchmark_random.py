import unittest

import numpy as np
import pandas as pd

from scripts import sector_selection_random as fixed
from scripts import stock_benchmark_random as random


CFG = {"screen": {"cost_bps_per_side": 2, "borrow_rate": .01}}


class RandomStockTests(unittest.TestCase):
    def setUp(self):
        self.sessions = pd.bdate_range("2024-05-24", periods=15).delete(1)
        self.calendar = pd.DataFrame({
            "trade_date": self.sessions, "fold": ["f"] * 8 + ["g"] * 6,
        })
        self.settings = {"seed": 1708, "paths": 20}
        self.schedule = pd.DataFrame([
            {"fold": "f" if day < 8 else "g", "forecast_date": self.sessions[day],
             "sector": sector, "benchmark": "ETF", "budget": .03 if sector == "a" else .07}
            for day in [0, 1, 2, 3, 8, 9] for sector in ["a", "b"]
        ])
        self.universe = pd.concat([
            self.schedule.drop(columns="budget").assign(
                stock=self.schedule.sector + str(i), rolling_beta=.12 + .23*i
            ) for i in range(6)
        ], ignore_index=True)
        self.prices = pd.concat([
            pd.DataFrame({"symbol": symbol, "trade_date": self.sessions,
                          "open": 50. + 5 * i + np.arange(14) * (i * .03 - .1),
                          "close": 51. + 5 * i + np.arange(14) * (.35 - .02*i)})
            for i, symbol in enumerate([*self.universe.stock.unique(), "ETF"])
        ], ignore_index=True)

    def simulate(self, schedule=None, prices=None):
        return random.simulate(
            self.universe, self.schedule if schedule is None else schedule,
            self.prices if prices is None else prices, self.sessions, self.calendar.iloc[::-1],
            CFG, self.settings,
        )

    def test_all_thirty_pairs_are_distinct_and_equiprobable_by_construction(self):
        groups, codes = random.draw_codes(self.universe, self.settings)
        self.assertEqual(codes.shape, (20, len(groups)))
        long, short = random._slots(np.arange(30, dtype=np.uint8))
        self.assertEqual(set(zip(long, short)), {(i, j) for i in range(6) for j in range(6) if i != j})
        self.assertEqual(codes.dtype, np.uint8)
        self.assertTrue((codes < 30).all())

    def test_universe_first_draws_reproducible_across_schedules(self):
        full = random.draw_path(self.universe, self.schedule, self.settings)
        subset = self.schedule.iloc[[11, 4, 8, 0, 5]]
        actual = random.draw_path(self.universe.iloc[::-1], subset, self.settings)
        expected = full.iloc[sorted(subset.index)].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertTrue(actual.long.ne(actual.short).all())
        a = actual.long.str[-1].astype(int)
        b = actual.short.str[-1].astype(int)
        np.testing.assert_allclose(actual.hedge, (b - a) * .23)
        np.testing.assert_allclose((2 + actual.hedge.abs()) * actual.entry_weight, actual.budget)
        one = self.simulate(self.schedule[self.schedule.sector.eq("a")])
        np.testing.assert_allclose(one["gross_exposure"][:, 0], .03)
        # The two sectors share an ETF and can have opposing hedge orders.
        self.assertTrue((self.simulate()["gross_exposure"][:, 0] < .099).any())

    def test_agrees_with_v5_daily_costs_turnover_and_exposure(self):
        paths = self.simulate()
        for index in [0, 3, 18]:
            picked = random.draw_path(self.universe, self.schedule, self.settings, index)
            expected = fixed.simulate(picked, picked.entry_weight.to_numpy()[None], self.prices,
                                      self.sessions, self.calendar, CFG)
            self.assertEqual(set(paths), set(expected))
            for name, values in paths.items():
                with self.subTest(index=index, name=name):
                    self.assertEqual(values.shape, (20, 14))
                    np.testing.assert_allclose(values[index], expected[name][0], atol=1e-14, rtol=0.)
            self.assertEqual(paths["overnight_return"][index, 8], 0.)
        self.assertTrue(np.all(paths["short_dollar_days"][:, 0] > .1))

    def test_supplementary_permutations_keep_repeated_choices_and_price_the_new_hedges(self):
        template = self.schedule.assign(long=self.schedule.sector + "0", short=self.schedule.sector + "1")
        template.loc[2, ["long", "short"]] = ["a1", "a0"]
        template.loc[4, "long"] = "a2"
        draws = random.simulate(self.universe, self.schedule, self.prices, self.sessions,
                                self.calendar, CFG, self.settings, template=template)
        seen = set()
        for i in range(self.settings["paths"]):
            picked = random.draw_path(self.universe, self.schedule, self.settings, i, template=template)
            seen.add(picked.long.iloc[0])
            for sector in ["a", "b"]:
                # Each original name maps to one unique replacement across dates, legs and folds.
                mask = template.sector.eq(sector)
                original = template.loc[mask, ["long", "short"]].to_numpy().ravel()
                actual = picked.loc[mask, ["long", "short"]].to_numpy().ravel()
                self.assertTrue(all(name.startswith(sector) for name in actual))
                np.testing.assert_array_equal(original[:, None] == original, actual[:, None] == actual)
            if i == 0:
                reference = fixed.simulate(picked, picked.entry_weight.to_numpy()[None], self.prices,
                                           self.sessions, self.calendar, CFG)
                for field, values in draws.items():
                    np.testing.assert_allclose(values[i], reference[field][0], atol=1e-14, rtol=0.)
        self.assertGreater(len(seen), 1)
        with self.assertRaisesRegex(ValueError, "distinct"):
            random.draw_path(self.universe, self.schedule, self.settings,
                             template=template.assign(long=template.short))

    def test_empty_schedule_and_invalid_inputs(self):
        for field in self.simulate(self.schedule.iloc[:0]).values():
            self.assertFalse(field.any())
        with self.assertRaisesRegex(ValueError, "six"):
            random.draw_codes(self.universe.iloc[:-1], self.settings)
        with self.assertRaisesRegex(ValueError, "match"):
            self.simulate(self.schedule.assign(benchmark="other"))
        with self.assertRaisesRegex(ValueError, "budget"):
            self.simulate(self.schedule.assign(budget=-.1))
        with self.assertRaisesRegex(ValueError, "price"):
            self.simulate(prices=self.prices.drop(0))
        for frame in (self.universe, self.schedule):
            frame.loc[frame.forecast_date.eq(self.sessions[3]), "forecast_date"] = self.sessions[4]
        with self.assertRaisesRegex(ValueError, "fold"):
            self.simulate()


if __name__ == "__main__":
    unittest.main()
