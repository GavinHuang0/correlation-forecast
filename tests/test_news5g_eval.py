"""Synthetic checks for 5G timing, placebo assignment, shrinkage and score arithmetic."""
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import news5g_eval as e


def toy():
    dates = pd.bdate_range("2024-07-01", "2026-06-30")
    t = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=[e.DATE, "stock"]).to_frame(index=False)
    t["sector"] = "group"
    t["target"] = "t2_loo"
    t["end_date"] = t.forecast_date + pd.offsets.BDay(4)
    t["fold"] = np.where(t.forecast_date < "2025-01-01", "fold_10",
                         np.where(t.forecast_date < "2025-07-01", "fold_11",
                                  np.where(t.forecast_date < "2026-01-01", "fold_12", "fold_13")))
    t["session"] = pd.factorize(t.forecast_date)[0]
    t["event"] = t.session.mod(25).eq(0) & t.stock.eq("B")
    t["post"] = t.session.mod(25).eq(1) & t.stock.eq("B")
    t["protected"] = t.event | t.post
    t["jump"] = t.session.mod(17).eq(8)
    # A calendar and cross-section pattern predictable from the included inputs.
    x = np.column_stack([np.sin(t.session), t.stock.eq("A"), np.ones(len(t))])
    t["benchmark_z"] = .7 + np.cos(t.session) * .05
    t["actual_fisher_z"] = t.benchmark_z + .3 * x[:, 0] + .1 * x[:, 1]
    t["actual_correlation"] = np.tanh(t.actual_fisher_z)
    t["previous_2c_z"] = t.benchmark_z + .1 * ~t.protected
    t["path_lag"] = t.benchmark_z + .03 * ~t.protected
    return t, x


class ForecastCorrection(unittest.TestCase):
    def test_constant_columns_and_residual_mean(self):
        x = np.column_stack([[-1., 1.], [1., 1.]])
        result = e.shift(x, np.array([1., 3.]), np.array([[1., 1.], [100., 20.]]))
        # The first slope is 2 / (2 + 2), and inference clips the second row at +5 SD.
        np.testing.assert_allclose(result, [.5, 2.5])
        np.testing.assert_array_equal(e.shift(x, np.ones(2), x), [0, 0])

    def test_protection_and_warmup(self):
        p, x = toy()
        raw, logs = e.walk(p, x)
        first = logs[logs.ready].first_test.min()
        self.assertTrue(logs.loc[logs.ready, "train_dates"].ge(e.WARMUP).all())
        self.assertTrue(logs.loc[~logs.ready, "train_dates"].lt(e.WARMUP).all())
        self.assertTrue((logs.loc[logs.ready, "last_label"] < logs.loc[logs.ready, "first_test"]).all())
        np.testing.assert_array_equal(raw[(p.forecast_date < first) | p.protected], 0)
        self.assertGreater(np.count_nonzero(raw), 100)
        changed = p.copy()
        changed.loc[p.protected, "actual_fisher_z"] += 2
        np.testing.assert_array_equal(e.walk(changed, x)[0], raw)

    def test_unfinished_labels_and_next_month_inputs(self):
        p, x = toy()
        first = p.loc[p.forecast_date.ge("2025-04-01"), "forecast_date"].iloc[0]
        changed = p.copy()
        changed.loc[changed.end_date.ge(first), "actual_fisher_z"] += 300
        changed_x = x.copy()
        changed_x[p.forecast_date.gt(first)] *= 33
        a = e.walk(p, x)[0]
        b = e.walk(changed, changed_x)[0]
        np.testing.assert_array_equal(a[p.forecast_date.le(first)], b[p.forecast_date.le(first)])
        self.assertTrue((p.end_date.eq(first) & p.forecast_date.lt(first)).any())

    def test_counterfactual_inputs_do_not_retrain(self):
        p, x = toy()
        replacement = x.copy()
        mask = p.forecast_date.between("2025-04-01", "2025-04-11")
        replacement[mask] = 5
        a = e.walk(p, x)[0]
        b = e.walk(p, x, forecast_x=replacement)[0]
        np.testing.assert_array_equal(a[~mask], b[~mask])
        self.assertGreater(np.max(np.abs(a - b)), .01)

    def test_remove_spring_from_history(self):
        p, x = toy()
        changed = p.copy()
        changed.loc[e.spring(p), "actual_fisher_z"] += 100
        self.assertTrue(e.spring(p)[p.forecast_date.eq("2025-03-20")].all())
        base = e.walk(p, x, exclude_spring=True)[0]
        shock = e.walk(changed, x, exclude_spring=True)[0]
        np.testing.assert_array_equal(base, shock)
        self.assertGreater(np.max(np.abs(base - e.walk(changed, x)[0])), .01)

    def test_no_missing_cells_or_reversed_dates(self):
        p, x = toy()
        with self.assertRaises(ValueError):
            e.walk(p.iloc[::-1], x)
        x[-1, 0] = np.nan
        with self.assertRaises(ValueError):
            e.walk(p, x)

    def test_placebo_identity(self):
        p, _ = toy()
        p = p.iloc[:30]
        keys = p[e.KEY]
        x = np.column_stack([p.session, np.arange(len(p)) % 3, np.ones(len(p))])
        out = e.placebos(keys, x)
        np.testing.assert_array_equal(out["delay"][:3], 0.)
        np.testing.assert_array_equal(out["delay"][3:], x[:-3])
        self.assertTrue((out["shuffled"][3:, 0] < x[3:, 0]).all())
        np.testing.assert_array_equal(out["shuffled"][3:, 1], x[3:, 1])
        self.assertTrue((np.ptp(out["shuffled"][:, 0].reshape(-1, 3), axis=1) == 0).all())
        np.testing.assert_array_equal(out["wrong"][:, 0], x[:, 0])
        self.assertTrue((out["wrong"][:, 1] != x[:, 1]).all())
        with self.assertRaises(ValueError):
            e.placebos(keys.iloc[:-1], x[:-1])

    def test_summary_and_paired_contrasts(self):
        p, x = toy()
        arrays = dict(simple=x[:, :1], hybrid=x, **e.placebos(p[e.KEY], x))
        with threadpool_limits(limits=1):
            out, pred, summary = e.evaluate(p, arrays, [("hybrid", "simple")], p.stock.eq("B"))
        self.assertEqual(summary["rows"], len(p))
        self.assertFalse(pred.v1.isna().any())
        self.assertTrue(pred["refit_ex_spring__hybrid"].isna().equals(e.spring(p)))
        np.testing.assert_array_equal(pred.loc[p.protected, "hybrid"], p.loc[p.protected, "benchmark_z"])
        np.testing.assert_allclose((pred.full__hybrid - pred.v1).abs().max(), .1)
        for r in out["scores"].itertuples():
            if r.family != "v1" or r.model != "hybrid":
                continue
            column = "hybrid" if r.sample != "refit_ex_spring" else "refit_ex_spring__hybrid"
            mask = {"all": p.stock.notna(), "active": p.forecast_date.ge(summary["first_active"]),
                    "after_march": p.forecast_date.ge("2026-04-01"), "refit_ex_spring": ~e.spring(p)}[r.sample]

            def gain(j):
                if r.scale == "z":
                    err = pred.loc[j, [column, "v1"]].sub(p.loc[j, "actual_fisher_z"], axis=0)
                else:
                    err = np.tanh(pred.loc[j, [column, "v1"]]).sub(p.loc[j, "actual_correlation"], axis=0)
                return 100 * (1 - err[column].pow(2).sum() / err.v1.pow(2).sum())

            self.assertAlmostEqual(gain(mask), r.gain)
            for fold in p.fold.unique():
                sub = mask & p.fold.eq(fold)
                if sub.any():
                    self.assertAlmostEqual(gain(sub), getattr(r, fold))
            self.assertTrue(r.sim_lo <= r.gain <= r.sim_hi)
        self.assertEqual(set(out["scores"].family), {"v1", "placebo", "contrasts", "full", "previous", "path"})


if __name__ == "__main__":
    unittest.main()
