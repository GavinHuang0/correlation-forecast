"""Timing and extraction invariants of the macro study."""
from datetime import date
import unittest

import numpy as np
import pandas as pd

from scripts.macro_features import standardize
from scripts.macro_stock import CAL,X,INTER,inputs,ridge
from scripts.macro_weekly import extract


class MacroTest(unittest.TestCase):
    def test_scale_counts_only_earlier_available_releases(self):
        s=pd.Series([1.,1.,np.nan,1.,1.,1.,1.,-18.,2.])
        z,scale=standardize(s)
        self.assertTrue(z[:7].isna().all())
        self.assertEqual(scale[7],1.)
        self.assertEqual(z[7],-3.)
        self.assertAlmostEqual(scale[8],np.sqrt(330/7))

    def test_scale_expires_25th_prior_value(self):
        values=pd.Series([300.]+[2.]*24+[5.,3.])
        z,rms=standardize(values)
        self.assertEqual(rms[25],2.)
        self.assertEqual(z[25],2.5)
        values.iloc[26]=np.nan
        pd.testing.assert_series_equal(standardize(values)[0][:26],z[:26])

    def test_ridge_ignores_heldout_labels_and_constant_training_columns(self):
        a=pd.DataFrame(dict(x=[1.,3.,5.],c=0.,y=[1.,2.,3.]))
        b=pd.DataFrame(dict(x=[3.,4.],c=[1.,10.],y=[90.,80.]))
        v=ridge(a,b,["x","c"],"y")
        np.testing.assert_allclose(v,ridge(a,b[["x"]],["x"],"y"))
        self.assertAlmostEqual(v[0],2.)
        self.assertAlmostEqual(v[1],2.25)
        self.assertAlmostEqual(v[1],ridge(a,b.tail(1),["x","c"],"y")[0])

    def test_carry_cannot_lead_or_outlast_window(self):
        signal=pd.DataFrame(0.,index=range(6),columns=CAL+X+INTER+["reaction","reaction_abs","known"])
        signal.loc[1,["known","ppi_day","ppi_z","ppi_abs"]]=1.
        carried=inputs(signal,3)
        np.testing.assert_array_equal(carried.known,[0,1,1,1,0,0])
        for name in ("ppi_z","magnitude","direction","ppi_day"):
            np.testing.assert_array_equal(carried[name],[0,1,.5,.25,0,0])
        self.assertEqual(signal.ppi_z.sum(),1.)

    def test_survey_ignores_house_view_and_requires_correct_input_units(self):
        header="Data".ljust(52)+"Consensus".ljust(18)+"First Trust"
        line="1/5 / Fri 7:30 am Nonfarm Payrolls - Dec".ljust(52)
        def parse(consensus):
            text="Bloomberg\n"+header+"\n"+line+consensus.ljust(18)+"239K"
            return extract(text,date(2024,1,2))
        self.assertEqual(parse(""),[])
        self.assertEqual(parse("2%"),[])
        self.assertEqual(parse("170K"),[dict(release_date="2024-01-05",indicator="nfp",
                                              period="2023-12",weekly=170.)])


if __name__=="__main__":
    unittest.main()
