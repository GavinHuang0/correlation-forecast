import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import hybrid_comparison as joint
from scripts import session_hedge_data as hedge


class HybridComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # More than ten stocks in each sector. A and B disagree on both
        # sector selections and pair hedge ratios on every date.
        cls.names = 11
        cls.cfg = {
            "screen": {"cost_bps_per_side": 2, "borrow_rate": .01},
            "portfolio": {"annualization": 252, "borrow_grid": [.01], "cost_grid_bps": [2, 5]},
            "inference": {"seed": 1729, "block_sessions": [10, 20], "resamples": 5000},
        }
        sessions = pd.bdate_range("2025-02-03", periods=55).delete(36)
        full = pd.DataFrame({"fold": "fixed", "trade_date": sessions[7:]})
        cls.start = sessions[29]
        groups = ["Semiconductors", "Industrials", "Energy", "Health Care", "Financials"]
        rng = np.random.default_rng(13)
        symbols = [f"{s}{k}" for s in groups for k in range(cls.names)] + ["ETF" + s for s in groups]
        prices = pd.DataFrame([
            dict(symbol=s, trade_date=date, open=75+i+rng.uniform(), close=75+i+rng.uniform())
            for date in sessions for i, s in enumerate(symbols)])
        raw, pairs = [], []
        for t in range(7, len(sessions)-4):
            for i, s in enumerate(groups):
                keys = dict(fold="fixed", forecast_date=sessions[t], sector=s, benchmark="ETF"+s)
                beta = rng.uniform(.2, 2., size=cls.names)
                for k in range(cls.names):
                    raw.append(dict(**keys, stock=f"{s}{k}", rolling_beta=beta[k], asof_session=sessions[t-1]))
                for offset, model in enumerate("AB"):
                    left = (t+offset) % cls.names
                    right = (left+1) % cls.names
                    rank = 1+(i+t+offset) % 5
                    h = beta[right]-beta[left]
                    gross = 2+abs(h)
                    pairs.append(dict(**keys, model=model, end_date=sessions[t+4], long=f"{s}{left}",
                                      short=f"{s}{right}", long_beta=beta[left], short_beta=beta[right],
                                      hedge=h, gross_factor=gross, entry_weight=.02/gross,
                                      expected_net=.001*(3-rank), recent_fallback=False, rank_net=rank,
                                      size_net=.1/3/gross if rank <= 3 else 0.))
        panel, paths = hedge.build(pd.DataFrame(raw), prices, sessions, "fixed")
        cls.pairs = pd.DataFrame(pairs).sample(frac=1, random_state=5)
        cls.market = panel, paths, prices, sessions, full

    def test_exact_stock_and_sector_splice(self):
        h = joint.hybrid_pairs(self.pairs)
        a, b = (joint.sectors.validate(self.pairs[self.pairs.model.eq(m)]) for m in "AB")
        self.assertTrue(h.model.eq("H").all())
        self.assertTrue(h.rank_net.equals(a.rank_net))
        self.assertTrue(h.expected_net.equals(a.expected_net))
        self.assertTrue(h.stock_expected_net.equals(b.expected_net))
        self.assertFalse(h.size_net.equals(a.size_net))
        fields = ["forecast_date", "sector", "long", "short", "hedge", "long_beta", "short_beta", "entry_weight"]
        pd.testing.assert_frame_equal(h[fields], b[fields])
        np.testing.assert_allclose(h.size_net*h.gross_factor, (a.rank_net <= 3)*(.1/3))
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            joint.hybrid_pairs(self.pairs.assign(
                end_date=self.pairs.end_date + pd.to_timedelta(self.pairs.model.eq("B").astype(int), unit="D")))
        with self.assertRaises(ValueError):
            joint.hybrid_pairs(self.pairs.iloc[1:])

    def test_paired_controls_flat_start_and_costs(self):
        with tempfile.TemporaryDirectory() as folder:
            checks, tables = joint.run(*self.market, self.pairs, self.start, folder, self.cfg, self.names)
            daily = pd.read_parquet(Path(folder)/"daily.parquet")
            for model in joint.ARMS:
                audit = checks["sector"][model]
                self.assertEqual((audit["warmup_sessions"], audit["evaluation_sessions"], audit["entry_dates"]),
                                 (22, 25, 21))
                self.assertLessEqual(audit["max_original_daily_error"], 1e-12)
                self.assertLessEqual(audit["max_batch_error"], 1e-12)
            b = pd.read_parquet(Path(folder)/"B_history.parquet")
            h = pd.read_parquet(Path(folder)/"H_history.parquet")
            pd.testing.assert_frame_equal(b, h)
            ranked = pd.read_parquet(Path(folder)/"H_selections.parquet")
            first = ranked[ranked.forecast_date.eq(self.start)].set_index("sector")
            np.testing.assert_allclose(first.trailing_net, b[b.index < self.start].tail(20).sum().loc[first.index])

        self.assertEqual(daily.trade_date.min(), self.start)
        np.testing.assert_allclose(daily.loc[daily.trade_date.eq(self.start), "gross_exposure"], .10)
        np.testing.assert_allclose(daily.loc[daily.trade_date.eq(self.start), "overnight_return"], 0.)
        np.testing.assert_allclose(daily.loc[daily.trade_date.eq(daily.trade_date.max()), "short_dollar_days"], 0.)
        tables_by_model = tables["overview"].set_index("model")
        totals = daily.groupby(["model", "variant"]).net_return.sum()
        for model, row in tables_by_model.iterrows():
            active = daily[daily.model.eq(model) & daily.variant.eq("model")]
            self.assertAlmostEqual(row.total_net, active.net_return.sum())
            self.assertAlmostEqual(row.period_net_5bp, row.total_net-.0003*active.turnover.sum())
            sector = tables["sectors"]
            pnl = sector[sector.model.eq(model)].set_index("sector").period_net
            self.assertAlmostEqual(pnl.sum(), row.total_net)
            self.assertAlmostEqual(pnl.drop(["Energy", "Semiconductors"]).sum(), row.period_ex_energy_semis)
            self.assertAlmostEqual(pnl.drop(["Health Care", "Semiconductors"]).sum(), row.period_ex_health_semis)
        self.assertEqual(len(tables["controls"]), 12)
        for row in tables["controls"].itertuples():
            self.assertEqual(row.paths, 1000)
            self.assertAlmostEqual(row.mean_net, totals[row.model, row.variant])
        tests = tables["comparisons"]
        self.assertEqual(len(tests), 90)
        for row in tests.itertuples():
            base = 0. if row.base == "zero" else (
                totals[row.base, "model"] if row.base in joint.ARMS else totals[row.candidate, row.base])
            self.assertAlmostEqual(row.period_estimate, totals[row.candidate, "model"] - base)
            self.assertAlmostEqual(row.estimate, row.period_estimate*252/25)
        block = tests[tests.block_sessions.eq(10)]
        self.assertEqual(len(block[block.primary]), 21)
        # Independent calculation on shared whole-date blocks, truncated to 25 sessions.
        by_name = daily[daily.variant.eq("model")].pivot(index="trade_date", columns="model", values="net_return")
        draws = np.random.default_rng([1729, 10]).integers(0, 16, size=(5000, 3))
        idx = (draws[:, :, None]+np.arange(10)).reshape(5000, -1)[:, :25]
        for left, right in (("H", "A"), ("H", "B"), ("B", "A")):
            gap = (by_name[left] - by_name[right]).to_numpy()
            row = block[block.candidate.eq(left) & block.base.eq(right)].iloc[0]
            np.testing.assert_allclose([row.period_ci_low, row.period_ci_high],
                                       np.quantile(gap[idx].sum(axis=1), [.025, .975]), atol=1e-13)

    def test_primary_and_head_to_head_decisions_are_separate(self):
        overview = pd.DataFrame({"model": list("ABH"), "total_net": [0., .01, .02]})
        rows = [(m, base) for m in joint.ARMS for base in joint.PRIMARY] + [("H", "A"), ("H", "B")]
        tests = pd.DataFrame(rows, columns=["candidate", "base"]).assign(block_sessions=10, period_ci_low=.001)
        tests.loc[tests.base.eq("stock_reversal") & tests.candidate.eq("B"), "period_ci_low"] = 0.
        expected = {"supported": {"A": False, "B": False, "H": True}, "hybrid_superior": True}
        self.assertEqual(joint.decision(overview, tests), expected)
        tests.loc[tests.base.eq("A"), "period_ci_low"] = -.01
        self.assertFalse(joint.decision(overview, tests)["hybrid_superior"])
        with self.assertRaisesRegex(ValueError, "Missing required"):
            joint.decision(overview, tests.iloc[:-1])

    def test_incomplete_warmup_or_scored_period_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for invalid in (self.market[-1].trade_date.iloc[19], self.market[-1].trade_date.iloc[-20]):
                with self.assertRaisesRegex(ValueError, "sessions"):
                    joint.run(*self.market, self.pairs, invalid, folder, self.cfg, self.names)


if __name__ == "__main__":
    unittest.main()
