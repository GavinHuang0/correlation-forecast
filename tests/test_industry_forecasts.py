"""Chronology, calibration and comparison tests for the industry experiments."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import industry_forecasts as f, industry_control as control


class IndustryForecastTests(unittest.TestCase):
    def test_prior_selection_by_sector_excludes_protected_and_future(self):
        rows = []
        for n,fold in enumerate(["fold_09",*f.WINDOWS]):
            for sec,y in (("A",0.),("B",1.)):
                for protected in (False,True):
                    day = pd.Timestamp("2024-01-01")+pd.Timedelta(days=n*100)
                    rows.append(dict(fold=fold,sector=sec,extended=protected,target="t2_etf",
                        forecast_date=day,end_date=day+pd.Timedelta(days=4),
                        actual_fisher_z=(10. if protected else y),
                        **{name:(2. if protected else share) for name,share in f.SHARES.items()}))
        p = pd.DataFrame(rows)
        y,audit = f.select_share(p,True)
        np.testing.assert_allclose(y.iloc[4:8],[0.,2.,1.,2.])
        self.assertTrue(all(rec["last_label"]<rec["first_test"] for rec in audit))
        p.loc[p.fold.ge("fold_10"),"actual_fisher_z"] = -99.
        q = f.select_share(p,True)[0]
        np.testing.assert_array_equal(y.iloc[4:8],q.iloc[4:8])
        p.loc[p.fold.eq("fold_09"),"end_date"] = p.loc[p.fold.eq("fold_10"),"forecast_date"].min()
        with self.assertRaisesRegex(ValueError,"selection period"):
            f.select_share(p,False)

    def test_weighted_matrices_match_individual_calibrations(self):
        dates = pd.date_range("2023-12-27",periods=7)
        df = pd.DataFrame({"forecast_date":dates.repeat(30),"end_date":dates.repeat(30),
                           "fold":["fold_08"]*150+["fold_09"]*60})
        rng = np.random.default_rng(57)
        df["actual_fisher_z"] = rng.normal(size=len(df))
        x = pd.DataFrame({"one":1.,"x":rng.normal(size=len(df))})
        pred = pd.DataFrame(rng.normal(size=(len(df),3)),columns=list("abc"))
        w = rng.uniform(.1,1,size=(2,5))
        state = pd.DataFrame(index=dates)
        with patch.object(f.cal,"TEST",["fold_09"]),patch.object(f.cal,"_design",return_value=(
             x,{"joint":list(x)})), patch.object(f.adaptive,"date_weights",return_value={"both_recent":w}):
            out,log = f.calibrate("t2_etf",df,x,pred,state)
            for j in range(2):
                idx = slice(j*30,(j+1)*30)
                test = slice(150+j*30,180+j*30)
                factor = np.sqrt(np.repeat(w[j],30))[:,None]
                target = df.actual_fisher_z.to_numpy()[:150,None]-pred.to_numpy()[:150]
                slopes = np.linalg.lstsq(factor*x.to_numpy()[:150],factor*target,rcond=None)[0]
                want = pred.to_numpy()[test]+x.to_numpy()[test]@slopes
                np.testing.assert_allclose(out.iloc[idx],want,atol=1e-12)
            df.loc[df.fold.eq("fold_09"),"actual_fisher_z"] += 500
            again,_ = f.calibrate("t2_etf",df,x,pred,state)
            pd.testing.assert_frame_equal(out,again)
            self.assertEqual(log[0]["train_rows"],150)
            df.loc[149,"end_date"] = dates[5]
            with self.assertRaisesRegex(ValueError,"Immature"):
                f.calibrate("t2_etf",df,x,pred,state)

    def test_early_shift_protection_and_train_only(self):
        rng = np.random.default_rng(23)
        dates = pd.date_range("2024-01-01",periods=60)
        d = pd.DataFrame({"forecast_date":dates,"end_date":dates,
                          "fold":np.repeat(["fold_09",*f.WINDOWS],12)})
        for key in f.jump.PRICE+f.jump.PRE:
            d[key] = rng.normal(size=len(d))
        p = pd.DataFrame({"forecast_date":dates.repeat(2),"extended":[False,True]*60,
                         "actual_fisher_z":np.repeat(d.spy_overnight,2),"corrected":0.})
        before = f.early_adjustment(d,p)
        self.assertTrue(before[p.extended].eq(0.).all())
        self.assertTrue(before.iloc[:24].eq(0.).all())
        self.assertGreater(before.abs().sum(),1)
        p.loc[p.extended,"actual_fisher_z"] = 999.
        p.loc[p.forecast_date.ge(dates[-12]),"actual_fisher_z"] = 999.
        np.testing.assert_array_equal(before,f.early_adjustment(d,p))

    def test_random_group_comparison_averages_losses(self):
        d = pd.DataFrame({"forecast_date":pd.date_range("2024-07-01",periods=24),
                    "target":"t1_etf","fold":"fold_10","pooled":2.,"partial":1.,
                    "separate":1.,"actual_fisher_z":0.,"actual_correlation":0.})
        for name in ("mix","quarter"):
            d[name+"101"],d[name+"202"],d[name+"303"] = -2.,2.,1.
        scores = control.scores(d)
        result = scores.query("control=='average_loss' and scale=='z'")
        np.testing.assert_allclose(result.true_vs_control,100*(1-1/3))


if __name__=="__main__":
    unittest.main()
