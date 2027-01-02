import unittest

import numpy as np
import pandas as pd

from scripts import news5h_check as check


class IndependentCheck(unittest.TestCase):
    def test_lag_requires_previous_exchange_date(self):
        dates = pd.bdate_range("2024-07-01", periods=68)
        d = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["forecast_date", "stock"]).to_frame(index=False)
        d["sector"] = "industry"
        d["x"] = np.arange(len(d))
        d["y"] = d.groupby("stock").x.shift(1, fill_value=0)
        sets = {}
        for tag in check.SOURCES:
            sets.update({tag + "_combined": ["x"], tag + "_lag": ["y"], tag + "_joint": ["x", "y"]})
        self.assertEqual(check.check_lags(d, sets, d), dates[64])
        d.loc[d.index[-1], "y"] -= 8
        with self.assertRaises(AssertionError):
            check.check_lags(d, sets, d)

    def test_active_start_uses_completed_labels_only(self):
        dates = pd.bdate_range("2024-10-01", periods=100)
        d = pd.DataFrame(dict(forecast_date=dates, end_date=dates, protected=False))
        self.assertEqual(check.active_start(d, dates[0]), pd.Timestamp("2025-01-01"))
        d["end_date"] += pd.offsets.BDay(4)
        self.assertEqual(check.active_start(d, dates[0]), pd.Timestamp("2025-02-03"))

    def test_both_scales_and_fold_scores(self):
        d = pd.DataFrame(dict(forecast_date=pd.bdate_range("2024-07-01", periods=4),
                              fold=["fold_10"]*2+["fold_11"]*2, actual_fisher_z=0.,
                              actual_correlation=0., v1=1., candidate=[.5,.5,1.,1.]))
        stats = []
        for scale, ratio in [("z", .25), ("rho", (np.tanh(.5)/np.tanh(1.))**2)]:
            stats.append(dict(rows=4, dates=4, scale=scale, model="candidate", reference="v1",
                              gain=50*(1-ratio), fold_10=100*(1-ratio), fold_11=0.))
        stats = pd.DataFrame(stats)
        use = np.ones(4, bool)
        check.loss_check(d, stats, ["candidate"], use, "")
        with self.assertRaises(AssertionError):
            check.loss_check(d, stats.assign(fold_11=1.), ["candidate"], use, "")
        with self.assertRaises(ValueError):
            check.loss_check(d.assign(candidate=np.nan), stats, ["candidate"], use, "")


if __name__ == "__main__":
    unittest.main()
