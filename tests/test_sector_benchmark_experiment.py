import json
import unittest

import numpy as np
import pandas as pd

from scripts import sector_benchmark_experiment as v11


class SectorBenchmarkExperimentTests(unittest.TestCase):
    def test_requires_all_four_comparisons_and_positive_returns(self):
        summary = pd.DataFrame([dict(study="expanded", model=m, variant="model", total_net=.02)
                                for m in "AB"])
        rows = pd.DataFrame([dict(study="expanded", candidate=m+"_model", base=m+"_"+v,
                                  block_sessions=10, ci_low=.01) for m in "AB" for v in v11.PRIMARY])
        self.assertEqual(v11.decision(summary, rows), {"A": True, "B": True})
        for variant in v11.PRIMARY:
            changed = rows.copy()
            changed.loc[changed.base.eq("B_"+variant), "ci_low"] = 0
            extra = pd.concat([rows.assign(study="prior"), rows.assign(block_sessions=20)])
            self.assertEqual(v11.decision(summary, pd.concat([changed, extra])), {"A": True, "B": False})
        self.assertEqual(v11.decision(summary.assign(total_net=0.), rows), {"A": False, "B": False})
        with self.assertRaises(ValueError):
            v11.decision(summary, rows.iloc[1:])

    def test_published_comparisons_and_replay(self):
        r = v11.RESULTS
        report = json.loads((r / "summary.json").read_bytes())
        spec, cfg = v11.load_design()
        self.assertEqual(report["protocol_sha256"], v11.data.sha256_file(v11.PROTOCOL))
        o = pd.read_csv(r / "overview.csv")
        monthly = pd.read_csv(r / "monthly.csv")
        controls = pd.read_csv(r / "controls.csv")
        controls = controls[controls.cost_bps.eq(2) & controls.borrow_rate.eq(.01)]
        contrasts = pd.read_csv(r / "comparisons.csv")
        self.assertEqual(report["supported"], v11.decision(o, contrasts))
        self.assertEqual(set(o.study), set(spec["studies"]))
        for name, dates in spec["studies"].items():
            frame = monthly.loc[monthly.study.eq(name)]
            by = frame.groupby(["model", "variant"])
            self.assertTrue(by.days.sum().eq(dates["days"]).all())
            period = by.net.sum()
            self.assertEqual(len(period), 20)
            totals = {m+"_"+v: net for (m,v),net in period.items()}
            totals["zero"] = 0.
            for model in "AB":
                audit = report["checks"][name][model]
                self.assertLessEqual(audit["max_original_daily_error"], 1e-12)
                self.assertLessEqual(audit["max_batch_error"], 1e-12)
                self.assertEqual(audit["entry_dates"], dates["entries"])
            for item in o[o.study.eq(name)].itertuples():
                self.assertAlmostEqual(item.total_net, period[item.model, item.variant], places=10)
                self.assertEqual(item.entries, dates["entries"]*(5 if item.variant == "all" else 3))
            for item in controls[controls.study.eq(name)].itertuples():
                self.assertAlmostEqual(item.mean_net, period[item.model, item.variant], places=10)
                self.assertEqual(item.paths, spec["random"]["paths"])
            gaps = contrasts[contrasts.study.eq(name)]
            expected = gaps.candidate.map(totals) - gaps.base.map(totals)
            np.testing.assert_allclose(expected, gaps.period_estimate, atol=1e-11, rtol=0.)
            np.testing.assert_allclose(expected * cfg["portfolio"]["annualization"] / dates["days"],
                                       gaps.estimate, atol=1e-11, rtol=0.)


if __name__ == "__main__":
    unittest.main()
