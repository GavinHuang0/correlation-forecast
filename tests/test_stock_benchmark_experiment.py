import hashlib
import json
import unittest

import numpy as np
import pandas as pd

from scripts import stock_benchmark_experiment as study


class StockBenchmarkExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tests = pd.DataFrame([
            dict(study="primary", signal="five", block_sessions=10, schedule=model + "_sectors",
                 candidate=model, base=base, ci_low=.001, folds_improved=3, folds_total=5)
            for model in "AB" for base in ("random", "reversal", "momentum")
        ])

    def test_requires_every_benchmark_on_own_sectors(self):
        self.assertEqual(study.decision(self.tests), {"A": True, "B": True})
        alternatives = pd.concat([self.tests.assign(signal="intraday"), self.tests.assign(study="long_ab"),
                                  self.tests.assign(block_sessions=20), self.tests.assign(schedule="all")])
        self.tests.loc[1, "ci_low"] = 0.
        self.tests.loc[5, "folds_improved"] = 2
        self.assertEqual(study.decision(pd.concat([self.tests, alternatives])), {"A": False, "B": False})

    def test_invalid_control_set_cannot_pass(self):
        for invalid in (self.tests.iloc[1:], self.tests.assign(folds_total=4), self.tests.assign(base="random")):
            with self.assertRaisesRegex(ValueError, "Incomplete primary"):
                study.decision(invalid)

    def test_published_returns_match_controls_and_frozen_design(self):
        folder = study.RESULTS
        report = json.loads((folder / "summary.json").read_bytes())
        digest = hashlib.sha256(study.PROTOCOL.read_bytes()).hexdigest()
        self.assertEqual(study.PROTOCOL.with_suffix(".sha256").read_text().split()[0], digest)
        self.assertEqual(report["protocol_sha256"], digest)
        tests = pd.read_csv(folder / "comparisons.csv")
        self.assertEqual(study.decision(tests), report["supported"])
        portfolio = pd.read_csv(folder / "overview.csv")
        random = pd.read_csv(folder / "random.csv").query("cost_bps == 2 and borrow_rate == .01")
        control = pd.read_csv(folder / "persistence.csv")
        expected = {(s, k) for s in ("primary", "long_ab", "nonlinear") for k in ("A_sectors", "B_sectors", "all")}
        self.assertEqual(set(portfolio.groupby(["study", "schedule"]).groups), expected)
        for (name, schedule), group in portfolio.groupby(["study", "schedule"]):
            with self.subTest(study=name, schedule=schedule):
                checks = report["checks"][name][schedule]
                self.assertLessEqual(checks["max_v6_daily_error"], 1e-12)
                self.assertLessEqual(checks["max_random_replay_error"], 1e-12)
                net = group.set_index("variant").annualized_net.to_dict()
                paths = random[(random.study == name) & (random.schedule == schedule)]
                self.assertEqual(paths.paths.item(), 1000)
                net.update(random=paths.mean_net.item(), zero=0.)
                primary = tests[(tests.study == name) & (tests.schedule == schedule)
                                & (tests.signal == "five") & (tests.block_sessions == 10)]
                self.assertEqual(len(primary), 14)
                np.testing.assert_allclose(primary.estimate, primary.candidate.map(net) - primary.base.map(net),
                                           rtol=0., atol=1e-11)
                supplementary = control[(control.study == name) & (control.schedule == schedule)]
                self.assertEqual(sorted(supplementary.variant), ["A", "B"])
                np.testing.assert_allclose(supplementary.model_net, supplementary.variant.map(net))
                self.assertTrue(supplementary.fraction_beaten.between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
