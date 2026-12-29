import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_rank as rank
from scripts import continuous_spread_experiment as experiment
from scripts.build_bollerslev_core_features import sha256_file


CONFIG = json.loads(Path("config/spread_return_v2.json").read_bytes())


class ContinuousRankingTests(unittest.TestCase):
    def setUp(self):
        self.group = pd.DataFrame({
            "fold": "fold_09", "sector": "s", "stock": list("ABCDEF"),
            "benchmark": "etf", "forecast_date": pd.Timestamp("2024-01-02"),
            "end_date": pd.Timestamp("2024-01-08"),
            "rolling_beta": np.linspace(.5, 1.5, 6),
            "score": np.arange(6, dtype=float), "actual_return": np.arange(6)*.001,
        })

    def test_pairwise_logit_is_directed_and_group_centered(self):
        examples = pd.concat([
            self.group.assign(x=self.group.score + i, context=i)
            for i in range(8)
        ])
        future = examples[["x", "context"]]
        scores, fit = rank.fit_scores(
            examples, future, list(future), "pairwise_logit", CONFIG["ranking"]
        )
        self.assertEqual(fit["features"], ["x"])
        self.assertEqual(fit["distinct_pairs"], 15*8)
        self.assertTrue((np.diff(scores.reshape(-1, 6), axis=1) > 0).all())
        np.testing.assert_allclose(scores[:6], scores[-6:])

    def test_calibration_never_reverses_a_losing_ranker(self):
        self.assertAlmostEqual(rank.calibrate(self.group), .001)
        losing = self.group.assign(actual_return=-self.group.actual_return)
        self.assertEqual(rank.calibrate(losing), 0.0)
        metrics = rank.realized_pairs(losing).iloc[0]
        self.assertAlmostEqual(metrics.rank_ic, -1)
        self.assertEqual(metrics.pair_accuracy, 0)
        picks = rank.choose_pairs(self.group.drop(columns="actual_return"))
        pd.testing.assert_frame_equal(picks, rank.choose_pairs(losing))

    def test_tie_handling_and_no_orders_in_cash(self):
        tied = self.group.sample(frac=1, random_state=1).assign(score=1)
        pairs = rank.screen(rank.choose_pairs(tied), 1, CONFIG)
        self.assertTrue(rank.orders(pairs, "all").empty)
        self.assertTrue(rank.orders(pairs, "screened").empty)
        self.assertEqual(rank.calibrate(tied), 0)
        metrics = rank.realized_pairs(tied).iloc[0]
        self.assertEqual(metrics.rank_ic, 0)
        self.assertEqual(metrics.pair_accuracy, .5)
        partial = self.group.assign(score=[0, 0, 1, 3, 3, 3])
        chosen = rank.choose_pairs(partial.sample(frac=1, random_state=1)).iloc[0]
        self.assertEqual((chosen.long, chosen.short), ("D", "A"))

    def test_hurdle_includes_hedge_and_calendar_day_borrow(self):
        pair = rank.choose_pairs(self.group)
        self.assertEqual(pair.hedge.iloc[0], -1)
        threshold = 2 * .0002 * 3 + .01 * 6/365 * 2
        scored = rank.screen(pair, .001, CONFIG)
        self.assertAlmostEqual(scored.cost_hurdle.iloc[0], threshold)
        self.assertTrue(scored.accepted.iloc[0])
        self.assertFalse(rank.screen(pair, .0001, CONFIG).accepted.iloc[0])
        flipped = rank.screen(pair.assign(hedge=1.0), .001, CONFIG)
        self.assertAlmostEqual(flipped.cost_hurdle.iloc[0], 2*.0002*3 + .01*6/365)

    def test_screen_skips_without_reallocating_capital(self):
        one = rank.choose_pairs(self.group)
        candidates = pd.concat([
            one.assign(sector=str(i), long=f"L{i}", short=f"S{i}", benchmark=f"E{i}",
                       gap=5. if i == 0 else .05)
            for i in range(5)
        ], ignore_index=True)
        picks = rank.screen(candidates, .001, CONFIG)
        all_orders = rank.orders(picks, "all")
        selected = rank.orders(picks, "screened")
        self.assertAlmostEqual(all_orders.weight.abs().sum(), .20)
        self.assertAlmostEqual(selected.weight.abs().sum(), .04)
        self.assertEqual(set(selected.symbol), {"L0", "S0", "E0"})
        self.assertAlmostEqual(selected.set_index("symbol").loc["E0", "weight"], -.2/15)

    def test_all_cash_charge_and_report(self):
        daily = pd.DataFrame({
            "trade_date": pd.bdate_range("2024-01-02", periods=5), "fold": "fold_09",
            "model": "A", "variant": "screened", "gross_return": 0., "turnover": 0.,
            "short_dollar_days": 0., "gross_exposure": 0., "max_abs_weight": 0.,
            "intraday_return": 0., "overnight_return": 0.,
        })
        stats = experiment.performance(daily, CONFIG)
        self.assertTrue((stats.annualized_net == 0.).all())
        self.assertTrue(stats.net_sharpe.isna().all())
        self.assertIsNone(experiment.records(stats)[0]["net_sharpe"])
        charged = experiment.charge_costs(
            daily.assign(turnover=2., short_dollar_days=3.), 2, .01
        )
        np.testing.assert_allclose(charged.net_return, -.0004 - .03/365)

    def test_locked_results_reconcile(self):
        root = experiment.RESULTS
        meta = json.loads((root/"manifest.json").read_bytes())
        self.assertEqual(meta["protocol_sha256"], sha256_file(Path("config/spread_return_v2.json")))
        for filename in ["summary.json", "ranking.csv", "portfolio.csv", "comparisons.csv"]:
            path = root/filename
            self.assertEqual(meta["sha256"][path.as_posix()], sha256_file(path))
        results = json.loads((root/"summary.json").read_bytes())
        for study in results["studies"].values():
            self.assertEqual(len({v["days"] for v in study["portfolio"]}), 1)
            for row in study["portfolio"]:
                self.assertAlmostEqual(
                    row["annualized_intraday"] + row["annualized_overnight"]
                    - row["annualized_trading_cost"] - row["annualized_borrow_cost"],
                    row["annualized_net"]
                )
                label = row["model"]+"_"+row["variant"]
                paired = next(x for x in study["comparisons"]
                              if x["candidate"] == label and x["base"] == "zero")
                self.assertAlmostEqual(row["annualized_net"], paired["estimate"])


if __name__ == "__main__":
    unittest.main()
