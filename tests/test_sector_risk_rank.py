import unittest

import numpy as np
import pandas as pd

from scripts import sector_risk_rank as ranking
from scripts.sector_risk_experiment import decision


class RiskRankingTests(unittest.TestCase):
    def setUp(self):
        self.pairs = pd.DataFrame({
            "model": "A", "fold": "f", "forecast_date": pd.Timestamp("2025-01-02"),
            "sector": list("abcde"), "available": 5, "rank": np.arange(1, 6),
            "expected_net": [.003, .002, .001, -.001, -.001],
            "sector_vol": [8., 1., 2., np.nan, 0.], "hedge_burden": [2., 1., 1., 1.5, 1.],
            "downside": [4., 1., 2., 4., 2.],
        })
        self.pairs["gross_factor"] = self.pairs.hedge_burden * 2
        self.pairs["entry_weight"] = .02 / self.pairs.gross_factor

    def test_risk_penalizes_both_signs_and_neutralizes_missing_values(self):
        data = ranking.rank(self.pairs)
        np.testing.assert_allclose(data.score_vol, [.00075, .004, .001, -.001, -.001])
        self.assertAlmostEqual(data.score_combined.iloc[0], .003 / np.cbrt(4 * 2 * 2))
        self.assertAlmostEqual(data.score_combined.iloc[3], -.001 * np.cbrt(1 * 1.5 * 2))
        self.assertEqual(data.rank_combined.iloc[3], 5)
        for bad in [np.nan, 0., -1.]:
            with self.assertRaises(ValueError):
                ranking.adjusted(np.array([.001]), np.array([bad]))

    def test_cost_only_fallback_ties_and_independent_group_medians(self):
        other = self.pairs.assign(model="B", expected_net=-.001, recent_fallback=True,
                                  sector_vol=np.nan, hedge_burden=1., downside=0.)
        later = self.pairs.assign(forecast_date=pd.Timestamp("2025-01-03"), sector_vol=100.)
        raw = pd.concat([self.pairs, later, other]).sample(frac=1, random_state=2)
        data = ranking.rank(raw)
        pd.testing.assert_frame_equal(data.iloc[:5][["score_vol", "rank_combined"]],
                                      ranking.rank(self.pairs)[["score_vol", "rank_combined"]])
        fallback = data[data.model.eq("B")]
        np.testing.assert_allclose(fallback.score_combined, -.001)
        self.assertEqual(fallback.sort_values("rank_combined").sector.tolist(), list("abcde"))

    def test_each_cohort_has_identical_gross_including_hedge(self):
        short = self.pairs.iloc[:2].assign(model="B", available=2)
        data = ranking.rank(pd.concat([self.pairs, short]))
        sizes = ranking.allocate(data, .02, ["net", "vol", "hedge", "downside", "combined"])
        for name, stocks in sizes.items():
            gross = stocks * data.gross_factor.to_numpy()
            n = 5 if name == "all" else 3
            np.testing.assert_allclose(sorted(gross[:5]), [0.] * (5 - n) + [.10 / n] * n)
            np.testing.assert_allclose(gross[5:], [.02, .02])
        with self.assertRaises(ValueError):
            ranking.validate(data, .02, {"net": sizes["net"] * 0})

    def test_incomplete_sector_set_and_changed_reference_order_fail(self):
        for bad in [self.pairs.iloc[:-1], self.pairs.assign(rank=1), pd.concat([self.pairs] * 2)]:
            with self.assertRaises(ValueError):
                ranking.rank(bad)

    def test_decision_separates_statistical_support_and_durability(self):
        rows = [dict(study=s, model=m, variant=v, annualized_net=.02,
                     through_2025=0. if (s, m) == ("long_ab", "A") else .01,
                     net_sharpe=1. if v == "combined" else .8, max_drawdown_on_reference=-.03)
                for s in ("primary", "long_ab") for m in "AB" for v in ("combined", "net")]
        tests = pd.DataFrame({"study": "primary", "candidate": ["A_combined", "B_combined"],
                              "base": ["A_net", "B_net"], "block_sessions": 10,
                              "sharpe_ci_low": [.1, 0.]})
        frame = pd.DataFrame(rows)
        self.assertEqual(decision(frame, tests), {"A": {"supported": True, "promising": False},
                                                  "B": {"supported": False, "promising": True}})
        frame.loc[frame.variant.eq("combined"), "max_drawdown_on_reference"] = -.04
        self.assertFalse(decision(frame, tests)["B"]["promising"])
        self.assertFalse(decision(frame.assign(annualized_net=0.), tests)["A"]["supported"])


if __name__ == "__main__":
    unittest.main()
