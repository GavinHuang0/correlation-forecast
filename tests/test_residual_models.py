"""Calibration and scoring checks for the residual experiments."""
import unittest

import numpy as np
import pandas as pd

from scripts import residual_profile as r, residual_models as m, residual_evidence as ev


def example():
    rng = np.random.default_rng(3456)
    dates = pd.bdate_range("2024-01-02", periods=130)
    p = pd.DataFrame(dict(forecast_date=dates.repeat(6), stock=list("ABCDEF")*130,
                          target="t2_etf", sector="S", extended=False))
    p["end_date"] = p.forecast_date + pd.offsets.BDay(4)
    p["fold"] = np.where(p.forecast_date.lt(dates[120]),"a","b")
    p = p[~p.forecast_date.isin(dates[116:120])].reset_index(drop=True)
    p["baseline"] = rng.normal(.7, .2, len(p))
    p["other"] = rng.normal(.5,.2,len(p))
    p["actual_fisher_z"] = p.baseline + rng.normal(0,.3,len(p))
    p["actual_correlation"] = np.tanh(p.actual_fisher_z)
    p.loc[p.stock.eq("B") & p.fold.eq("b"),"extended"] = True
    for f in r.RISK:
        p[f] = rng.normal(size=len(p))
        p["stale_"+f] = rng.normal(size=len(p))
    return p


class ResidualTests(unittest.TestCase):
    def test_no_current_outcomes_and_protected_window_unchanged(self):
        p = example()
        original, _ = m.correct(p,("a","b"))
        p.loc[p.fold.eq("b"),"actual_fisher_z"] = 1000.
        alternative, _ = m.correct(p,("a","b"))
        pd.testing.assert_frame_equal(original,alternative)
        kept = p.extended | p.fold.eq("a")
        self.assertTrue(original.loc[kept,m.NAMES].eq(p.baseline[kept],axis=0).all().all())
        self.assertGreater((original.slope_within-p.baseline).abs().sum(),0.)

    def test_maturity_required_for_all_labels(self):
        p = example()
        p.loc[0,"end_date"] = p.loc[p.fold.eq("b"),"forecast_date"].min()
        with self.assertRaisesRegex(ValueError,"immature"):
            m.correct(p,("a","b"))
        with self.assertRaisesRegex(ValueError,"Immature"):
            ev.repeated(p,"baseline",("a","b"))

    def test_later_forecast_levels_cannot_change_earlier_scales(self):
        p = example()
        first, _ = m.correct(p,("a","b"))
        last = p.forecast_date.eq(p.forecast_date.max())
        p.loc[last,"baseline"] = 1000.
        p.loc[last,"vix"] = 1000.
        second, _ = m.correct(p,("a","b"))
        pd.testing.assert_frame_equal(first[~last],second[~last])

    def test_slope_decomposition_recovers_forecast_change(self):
        p = example()
        p.loc[p.stock.isin(["C","E","F"]), "sector"] = "T"
        train = p.fold.eq("a")
        x, _ = m.regressors(p,train)
        np.testing.assert_allclose(x.deviation,x.cross_firm+x.cross_market+x.cross_sector)
        np.testing.assert_allclose(x.deviation[train].groupby(p.stock).mean(),0,atol=1e-13)
        np.testing.assert_allclose(x.cross_firm.groupby([p.sector,p.forecast_date]).mean(),0,atol=1e-13)

    def test_repeated_shrinks_local_bias_and_purges_between_blocks(self):
        p = example()
        p["actual_fisher_z"] = p.baseline - np.where(p.stock=="A",.6,0.)
        result, records = ev.repeated(p,"baseline",("a","b"))
        self.assertTrue(all(row["earlier_end"] < row["later_start"] and row["later_end"] < row["first_test"]
                            for row in records))
        a = p.stock.eq("A") & p.fold.eq("b")
        np.testing.assert_allclose(result[a]-p.baseline[a],-.25)
        np.testing.assert_array_equal(result[p.extended],p.baseline[p.extended])
        early = p.forecast_date.le(records[0]["earlier_end"])
        p.loc[early,"actual_fisher_z"] = 2*p.baseline[early]-p.actual_fisher_z[early]
        changed, _ = ev.repeated(p,"baseline",("a","b"))
        np.testing.assert_allclose(changed,p.baseline,atol=1e-13)

    def test_rolling_volatility_rank_never_uses_future_values(self):
        p = pd.DataFrame(dict(stock=["A","B"]*254, value=np.arange(508.)))
        score = r.ranked(p,p.value)
        self.assertTrue(score.iloc[:502].isna().all())
        self.assertEqual(score.iloc[502],1.)
        p.loc[506,"value"] = -500.
        after = r.ranked(p,p.value)
        np.testing.assert_array_equal(after[:506],score[:506])
        self.assertAlmostEqual(after.iloc[506],1/252)

    def test_omission_excises_all_overlapping_starts(self):
        d = pd.bdate_range(end=ev.SHOCK + pd.offsets.BDay(1),periods=7)
        p = pd.DataFrame(dict(forecast_date=d,end_date=d+pd.offsets.BDay(4)))
        self.assertEqual(list(ev.shock_window(p)),[False,True,True,True,True,True,False])
