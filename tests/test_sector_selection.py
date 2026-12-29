import json
import unittest

import numpy as np
import pandas as pd

from scripts import sector_selection as selection
from scripts import sector_selection_experiment as study


class OpportunityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"screen": {"cost_bps_per_side": 2, "borrow_rate": .01}}
        pairs, scores = [], []
        for model in "AB":
            for sector, hedge, gap in [("s1", 0., .003), ("s2", -1., .004), ("s3", 1., .0005)]:
                key = dict(forecast_date=pd.Timestamp("2024-01-02"), fold="f", model=model,
                           sector=sector, benchmark=sector)
                pairs.append(dict(**key, end_date=pd.Timestamp("2024-01-08"), hedge=hedge,
                                  long=sector+"L", short=sector+"S", variant="recent",
                                  accepted=True, entry_weight=.02/(2+abs(hedge))))
                scores.append(dict(**key, stock=sector+"L", rolling_beta=1.,
                                   score=gap if model == "A" else 0.))
                scores.append(dict(**key, stock=sector+"S", rolling_beta=1.+hedge, score=0.))
        self.pairs, self.scores = pd.DataFrame(pairs), pd.DataFrame(scores)
        self.cal = pd.DataFrame({"model": ["A", "B"], "fold": "f", "recent_fallback": [False, True]})

    def get(self):
        return selection.opportunities(self.pairs, self.scores, self.cal, self.cfg)

    def test_rank_dollars_after_hedge_and_calendar_borrow(self):
        result = self.get()
        a = result[result.model.eq("A")].set_index("sector")
        self.assertEqual(a["rank"].tolist(), [1, 2, 3])
        self.assertAlmostEqual(a.loc["s2", "expected_net"], (.004 - .0012 - .02*6/365)/3)
        b = result[result.model.eq("B")]
        self.assertTrue(b.expected_gross.eq(0.).all())
        self.assertTrue(b.expected_net.lt(0.).all())
        self.assertEqual(b.loc[b["rank"].eq(1), "sector"].item(), "s3")

    def test_eligibility_and_no_test_outcomes(self):
        result = self.get()
        self.scores["actual_return"] = np.arange(len(self.scores))
        self.pairs["realized_edge"] = -100.
        pd.testing.assert_frame_equal(self.get(), result)
        self.scores = self.scores.iloc[:-1]
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.get()

    def test_reject_inconsistent_fallback(self):
        self.cal["recent_fallback"] = False
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            self.get()

    def test_equal_budgets_cash_and_random_paths(self):
        for model, part in self.get().groupby("model"):
            actual = selection.weights(part, .02, [1, 2, 3])
            for arm in ["all", "top1", "top2", "top3"]:
                self.assertAlmostEqual(actual[arm] @ part.gross_factor, .06)
            self.assertEqual(np.count_nonzero(actual["cash"]), 2 if model == "A" else 0)
            for _, target, allocations in selection.controls(part, actual, {"seed": 10, "paths": 25}):
                study.check_controls(part, allocations, actual[target])
                if target == "top2":
                    with self.assertRaises(ValueError):
                        study.check_controls(part, allocations * 2, actual[target])

    def test_unbalanced_dates_and_no_recycling_skipped_slots(self):
        part = self.get().query("model=='A'").copy()
        part.loc[part["rank"].eq(2), "expected_net"] = -.0001
        second = part.iloc[:1].assign(forecast_date=pd.Timestamp("2024-01-03"), available=1)
        pairs = pd.concat([part, second], ignore_index=True)
        actual = selection.weights(pairs, .02, [2])
        np.testing.assert_allclose(actual["top2"] * pairs.gross_factor, [.03, .03, 0., .02])
        np.testing.assert_allclose(actual["cash"] * pairs.gross_factor, [.03, 0., 0., .02])
        for _, target, allocations in selection.controls(pairs, actual, {"seed": 2, "paths": 50}):
            study.check_controls(pairs, allocations, actual[target])

    def test_archived_results_and_locked_protocol(self):
        digest = study.sha256_file(study.PROTOCOL)
        self.assertEqual(digest, study.PROTOCOL.with_suffix(".sha256").read_text().split()[0])
        summary = json.loads((study.RESULTS / "summary.json").read_bytes())
        self.assertEqual(digest, summary["protocol_sha256"])
        self.assertEqual(set(summary["studies"]), {"primary", "long_ab", "nonlinear"})
        for report in summary["studies"].values():
            self.assertLess(max(report["checks"].values()), 1e-12)
            for row in report["controls"]:
                self.assertEqual(row["paths"], 1000)
                self.assertLessEqual(row["p025_net"], row["median_net"])
                self.assertLessEqual(row["median_net"], row["p975_net"])


if __name__ == "__main__":
    unittest.main()
