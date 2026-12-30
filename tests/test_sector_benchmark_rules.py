import unittest

import numpy as np
import pandas as pd

from scripts import sector_benchmark_rules as rules


class SectorRuleTests(unittest.TestCase):
    def setUp(self):
        self.sessions = pd.bdate_range("2026-01-01", periods=33)
        self.windows = {"main": 20, "additional": 5}
        sectors = list("ABCDE")
        self.history = pd.DataFrame(.001 * np.arange(5)[None, :] * np.ones((33, 1)),
                                    index=self.sessions, columns=sectors)
        self.prices = pd.DataFrame([
            dict(symbol="ETF" + s, trade_date=day, close=100. + t*(i+1))
            for i, s in enumerate(sectors) for t, day in enumerate(self.sessions)])
        raw = pd.DataFrame([
            dict(sector=s, benchmark="ETF" + s, fold="f", forecast_date=d, model="A",
                 long=s+"1", short=s+"2", long_beta=1., short_beta=1.+i/10, hedge=i/10,
                 gross_factor=2+i/10, entry_weight=.02/(2+i/10), expected_net=-float((i+t)%5),
                 rank_net=1+(i+t)%5, size_net=(.1/3/(2+i/10) if (i+t)%5 < 3 else 0.))
            for t, d in enumerate(self.sessions[21:-4]) for i, s in enumerate(sectors)])
        self.pairs = rules.validate(raw.iloc[::-1])

    def test_rank_uses_only_yesterdays_information(self):
        x = rules.rank(self.pairs, self.history, self.prices, self.sessions, self.windows)
        day = self.sessions[24]
        history = self.history.copy()
        history.loc[day:, "E"] = -100.
        prices = self.prices.copy()
        prices.loc[(prices.trade_date >= day) & prices.symbol.eq("ETFE"), "close"] = 1.
        changed = rules.rank(self.pairs, history, prices, self.sessions, self.windows)
        pd.testing.assert_frame_equal(x[x.forecast_date <= day], changed[changed.forecast_date <= day])
        affected = (x.forecast_date == self.sessions[25]) & (x.sector == "E")
        self.assertEqual(changed.loc[affected, "rank_profit"].item(), 5)
        self.assertEqual(changed.loc[affected, "rank_momentum"].item(), 5)
        self.assertEqual(changed.loc[affected, "rank_reversal"].item(), 1)
        first = x.iloc[4]
        self.assertEqual(first["asof"], self.sessions[20])
        self.assertAlmostEqual(first.etf_return, 200/100-1)
        self.assertAlmostEqual(first.etf_return5, 200/175-1)
        self.assertAlmostEqual(first.trailing_net, .004*20)
        self.assertAlmostEqual(first.trailing_net5, .004*5)

    def test_ties_are_alphabetical_and_budgets_include_the_hedge(self):
        x = rules.rank(self.pairs, self.history*0, self.prices.assign(close=1.), self.sessions, self.windows)
        for key in ["rank_profit", "rank_momentum", "rank_reversal"]:
            self.assertEqual(x[key][:5].tolist(), [1, 2, 3, 4, 5])
        weights = rules.allocations(x)
        for k, w in weights.items():
            n = 5 if k == "all" else 3
            np.testing.assert_allclose((w*x.gross_factor).groupby(x.forecast_date).sum(), .1)
            self.assertTrue((w > 0).reshape(-1,5).sum(axis=1).tolist() == [n]*(len(x)//5))
        np.testing.assert_array_equal(weights["model"], x.size_net)

    def test_draws_match_counts_and_shuffles_preserve_subsets(self):
        settings = {"paths": 23, "seed": 23, "shuffle_seed": 51}
        draws = dict(rules.random_weights(self.pairs, settings))
        other = dict(rules.random_weights(self.pairs.assign(model="B"), settings))
        for k, matrix in draws.items():
            np.testing.assert_array_equal(matrix, other[k])
            np.testing.assert_allclose((matrix * self.pairs.gross_factor.to_numpy()).reshape(23,-1,5).sum(2), .1)
        def subsets(take):
            return sorted(map(tuple, take.reshape(-1, 5)))
        for path in draws["shuffled"]:
            self.assertEqual(subsets(path>0), subsets(self.pairs.size_net.to_numpy()>0))

    def test_incomplete_or_inconsistent_inputs_fail(self):
        with self.assertRaisesRegex(ValueError, "five"):
            rules.validate(self.pairs.iloc[1:])
        with self.assertRaisesRegex(ValueError, "rank"):
            rules.validate(self.pairs.assign(expected_net=0.))
        with self.assertRaisesRegex(ValueError, "historical"):
            rules.rank(self.pairs, self.history.iloc[2:], self.prices, self.sessions, self.windows)


if __name__ == "__main__":
    unittest.main()
