import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from scripts import universe_transfer_experiment as study


class TransferExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = study.load_spec()
        universe = cls.spec["universe"]
        cls.reports = pd.read_csv(universe["membership"])
        cls.old = json.loads(Path(universe["prior"]).read_bytes())

    def test_membership_uses_reported_order_and_only_old_information(self):
        current, universe = study.validate_membership(self.reports.iloc[::-1], self.old, self.spec)
        self.assertEqual(len({name for group in universe["sectors"] for name in group["stocks"]}), 50)
        self.assertEqual(current.new_stock.sum(), 24)
        self.assertEqual(current.new_only.sum(), 20)
        self.assertTrue(current.loc[current.new_only, "new_stock"].all())
        for _, sector in current.groupby("sector"):
            eligible = sector[sector.new_stock].nsmallest(4, "reported_rank")
            self.assertEqual(set(eligible.stock), set(sector.loc[sector.new_only, "stock"]))

    def test_rejects_late_expired_or_corrupt_membership(self):
        for changed in ({"filed": "2026-07-01"}, {"effective_until_exclusive": "2026-12-28"},
                        {"stock": "duplicate"}, {"reported_rank": 2}, {"weight_pct": -1}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                study.validate_membership(self.reports.assign(**changed), self.old, self.spec)

    def test_preopen_gap_cancels_the_whole_entry_but_never_uses_future_values(self):
        required = list(study.models.T2.core_features) + ["rolling_beta", "persistence_correlation"]
        raw = pd.DataFrame(.1, index=range(6), columns=required)
        raw["forecast_date"] = pd.date_range("2026-08-03", periods=3).repeat(2)
        raw["actual_return"] = np.nan
        raw.loc[3, "persistence_correlation"] = np.nan
        result, skipped = study.filter_entries(raw)
        self.assertEqual(skipped, ["2026-08-04"])
        self.assertEqual(result.index.tolist(), [0, 1, 4, 5])

    def test_profit_and_all_three_lower_bounds_required(self):
        rows = pd.DataFrame([dict(study="expanded", variant=m, schedule=m + "_sectors", total_net=.001)
                             for m in "AB"])
        tests = pd.DataFrame([dict(study="expanded", schedule=m + "_sectors", candidate=m,
                                   base=b, block_sessions=10, ci_low=.01)
                              for m in "AB" for b in ("random", "reversal", "momentum")])
        self.assertEqual(study.decisions(rows, tests), {"A": True, "B": True})
        rows.loc[0, "total_net"] = 0
        tests.loc[4, "ci_low"] = -.01
        extra = pd.concat([tests.assign(block_sessions=20, ci_low=.1),
                           tests.assign(study="new_only", ci_low=.1)])
        self.assertEqual(study.decisions(rows, pd.concat([extra, tests])), {"A": False, "B": False})
        with self.assertRaises(ValueError):
            study.decisions(rows, tests.iloc[1:])

    def test_report_matches_monthly_net_profit_and_paired_comparisons(self):
        root = study.RESULTS
        output = json.loads((root / "summary.json").read_bytes())
        self.assertEqual(output["protocol_sha256"], study.data.sha256_file(study.PROTOCOL))
        self.assertEqual(output["fit"]["correlation"]["validation_last_label"], "2026-06-30")
        actual = pd.read_csv(root / "overview.csv")
        tests = pd.read_csv(root / "comparisons.csv")
        monthly = pd.read_csv(root / "monthly.csv")
        self.assertEqual(study.decisions(actual, tests), output["supported"])
        self.assertEqual(len(actual), 24)
        for key, group in monthly.groupby(["study", "schedule"]):
            with self.subTest(key=key):
                self.assertTrue(group.groupby("variant").days.sum().eq(103).all())
                realized = group.groupby("variant").net.sum().to_dict()
                realized["zero"] = 0.
                baseline = actual[(actual.study == key[0]) & (actual.schedule == key[1])]
                np.testing.assert_allclose(baseline.total_net, baseline.variant.map(realized), atol=1e-11, rtol=0.)
                pairs = tests[(tests.study == key[0]) & (tests.schedule == key[1])]
                self.assertEqual(len(pairs), 32)
                for row in pairs.itertuples():
                    base = "permutation_" + row.candidate if row.base == "permutation" else row.base
                    self.assertAlmostEqual(row.period_estimate, realized[row.candidate] - realized[base], places=10)
                if key[0] == "new_only":
                    picks = pd.read_csv(root / "selection.csv")
                    self.assertTrue(picks.loc[picks.study.eq("new_only"), "both_new"].eq(1).all())


if __name__ == "__main__":
    unittest.main()
