"""Synthetic checks for transfer of the company-name correction to a second feed."""
import unittest

import numpy as np
import pandas as pd

from scripts import news5g_fiscal as exp


def articles():
    d = pd.DataFrame(dict(stock=["ABC", "XYZ"], forecast_date=pd.Timestamp("2026-05-01"), sector="chips",
                          massive=[False, False], issuer_screen=[True, True], alpaca_clean=[True, True],
                          strict=[False, True], union=[True, True]))
    articles = pd.DataFrame(dict(key=["a", "b"], title=["ABC", "XYZ"], excerpt="", internal=False, cross=False,
                                 forecast_date=pd.Timestamp("2026-05-01")))
    articles["updated"] = articles["created"] = pd.to_datetime(["2026-05-01T11:59Z", "2026-05-01T12:00Z"])
    timing = pd.DataFrame(dict(id=["a", "b"], lag_hours=[72.01, 72.]))
    return articles, timing, d, {"ABC": ["ABC"], "XYZ": ["XYZ"]}


def panels():
    dates = pd.bdate_range("2026-01-01", "2026-05-05")
    p = pd.MultiIndex.from_product([dates, ["ABC", "XYZ"]], names=[exp.DAY, "stock"]).to_frame(index=False)
    p["target"], p["fold"], p["sector"] = "t2_loo", "fold_13", "chips"
    p["end_date"] = p.forecast_date + pd.offsets.BDay(4)
    p["protected"] = p.forecast_date.eq(pd.Timestamp("2026-05-04"))
    p["benchmark_z"] = 0.
    p["actual_fisher_z"] = p.stock.eq("ABC").astype(float) * .08
    p["actual_correlation"] = np.tanh(p.actual_fisher_z)
    hist = p[exp.KEY].assign(named=p.stock.eq("ABC"))
    flags = hist.loc[p.forecast_date.ge(exp.feed.START)].rename(columns={"named": "legacy"})
    flags[exp.ARMS] = True
    return p, hist, flags


class TestFiscal(unittest.TestCase):
    def test_staleness_and_strict_delay(self):
        flags, _ = exp.source_flags(*articles())
        self.assertEqual(flags.no_stale.tolist(), [False, True])
        self.assertEqual(flags.early.tolist(), [True, False])

    def test_drop_late_versions(self):
        items, timings, grid, aliases = articles()
        items.loc[0, "updated"] = pd.Timestamp("2026-05-01T13:00Z")
        with self.assertRaisesRegex(ValueError, "cutoff"):
            exp.source_flags(items, timings, grid, aliases)

    def test_fixed_binary_coefficient_and_protection(self):
        d, logs, records = exp.transfer(*panels())
        # Equal class frequencies. Ridge halves the .08 difference, then a half shift.
        np.testing.assert_allclose(d.combined - d.massive, [0., .02, 0., 0., 0., .02], atol=1e-14)
        np.testing.assert_allclose(d.full_combined - d.full_massive, [0., .04, 0., 0., 0., .04], atol=1e-14)
        self.assertEqual(records[1]["added"], 3)
        self.assertEqual(records[1]["changed"], 2)
        self.assertTrue(logs.last_label.lt(logs.first_test).all())

    def test_current_and_unfinished_labels_are_unavailable(self):
        p, h, f = panels()
        expected = exp.transfer(p, h, f)[0]
        p.loc[p.end_date.ge(exp.feed.START), "actual_fisher_z"] = 4.
        late = exp.transfer(p, h, f)[0]
        pd.testing.assert_frame_equal(expected[exp.ARMS], late[exp.ARMS])

    def test_missing_morning_is_an_error(self):
        p, h, f = panels()
        with self.assertRaisesRegex(ValueError, "coverage"):
            exp.transfer(p, h, f.iloc[1:])

    def test_attribution_matches_loss_ratio(self):
        d = exp.transfer(*panels())[0]
        row = next(exp.attribution(d))
        expected = 100 * (1 - ((d.combined - d.actual_fisher_z)**2).sum() /
                          ((d.massive - d.actual_fisher_z)**2).sum())
        self.assertAlmostEqual(row["gain"], expected)
        self.assertAlmostEqual(row["daily_contribution"] + row["within_contribution"], expected)


if __name__ == "__main__":
    unittest.main()
