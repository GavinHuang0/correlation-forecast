"""Information timing, cross-section and estimation tests for pre-open breadth."""
import unittest

import numpy as np
import pandas as pd

from scripts import residual_breadth as b


class TestBreadth(unittest.TestCase):
    def test_cutoff_in_both_time_zones(self):
        pm = pd.DataFrame(dict(symbol="ABC", close=[1., 2., 3., 4.],
                               trade_date=pd.to_datetime(["2024-01-09"]*2+["2024-07-09"]*2),
                               timestamp_utc=pd.to_datetime(["2024-01-09 13:30","2024-01-09 13:45",
                                                              "2024-07-09 12:30","2024-07-09 12:45"],utc=True),
                               bar_start_et=["08:30:00","08:45:00"]*2))
        marks = b.preopen(pm)
        np.testing.assert_array_equal(marks.close0845, [1.,3.])
        np.testing.assert_array_equal(marks.close0900, [2.,4.])
        pm.loc[0,"bar_start_et"] = "08:45:00"
        with self.assertRaisesRegex(ValueError, "timestamps"):
            b.preopen(pm)

    def test_own_stock_excluded_from_peer_mean(self):
        x = pd.DataFrame(dict(stock=list("ABCDEF"), sector="s", forecast_date=pd.Timestamp("2024-01-09"),
                              move=[-2.,1.,2.,np.nan,0.,-1.]))
        cols = b.signals(x)
        self.assertAlmostEqual(cols.loc[0, "specific"], np.log1p(2.5))
        self.assertAlmostEqual(cols.loc[0, "peer_move"]+cols.loc[0,"common_move"], np.log1p(.5))
        self.assertAlmostEqual(cols.loc[0, "peer_direction"]+cols.loc[0,"direction"], .25)
        self.assertTrue(np.isnan(cols.loc[3,"specific"]))
        with self.assertRaisesRegex(ValueError, "ordered"):
            b.signals(pd.concat([x,x]))

    def test_stale_shift_precedes_target_filtering(self):
        x = pd.DataFrame(dict(stock=list("ABC")*22, sector="s",
                              forecast_date=pd.bdate_range("2024-01-02",periods=22).repeat(3),
                              move=np.arange(66)/100))
        out = b.signals(x)
        np.testing.assert_allclose(out.iloc[60:].old_common_move, out.iloc[:6].common_move)
        self.assertTrue(out.iloc[:60].old_common_move.isna().all())

    def test_missing_validation_row_does_not_move_other_predictions(self):
        frame = pd.DataFrame(dict(a=[1.,2.,3.,4.], b=[5.,6.,8.,9.]))
        future = pd.DataFrame(dict(a=[2.,3.], b=[7.,8.]))
        y = np.array([.15,.25,.35,.45])
        before, coeff = b.corrections(frame, future, y)
        future.loc[1] = np.nan
        after, check = b.corrections(frame, future, y)
        self.assertEqual(after[1],0.)
        np.testing.assert_array_equal(coeff, check)
        self.assertEqual(before[0],after[0])

    def test_training_and_protection_boundaries(self):
        folds = b.study.cal.TEST
        p = pd.DataFrame(dict(fold=np.repeat(folds,3), forecast_date=pd.bdate_range("2024-01-02",
                              periods=len(folds)).repeat(3), stock=list("ABC")*len(folds),
                              sector="s", target="t1_loo", extended=[True,False,False]*len(folds),
                              actual_fisher_z=np.tile([.1,.2,.4],len(folds)), anchor_joint=.3))
        p["end_date"] = p.forecast_date
        x = p[b.KEYS].copy()
        for col in [*b.ALL,*b.MODELS["breadth_stale"]]:
            x[col] = np.arange(len(x))
        original, _ = b.predict(p,x,"anchor_joint")
        locked = p.extended | p.fold.eq(folds[0])
        self.assertTrue(original.loc[locked,list(b.MODELS)].eq(.3).all().all())
        p.loc[p.extended | p.fold.eq(folds[-1]),"actual_fisher_z"] = -100.
        changed,_ = b.predict(p,x,"anchor_joint")
        pd.testing.assert_frame_equal(original,changed)
        p.loc[1,"end_date"] = p.forecast_date.iloc[3]
        with self.assertRaisesRegex(ValueError,"Immature"):
            b.predict(p,x,"anchor_joint")
