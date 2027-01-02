"""Check FOMC event timing, fixed weights, units and ledger alignment."""
import unittest
import numpy as np
import pandas as pd
from scripts import macro_fed as fed


class MonetaryTests(unittest.TestCase):
    def test_equal_weighted_rate_surprise(self):
        df=pd.DataFrame([[.15,.195,.19,.165],[.1,-.1,-.1,.1]],columns=fed.ED)
        np.testing.assert_allclose(fed.basis_points(df),[17.5,0.0],atol=1e-12,rtol=0)

    def test_incomplete_curve(self):
        df=pd.DataFrame([[.15,.195,.19,np.nan]],columns=fed.ED)
        with self.assertRaises(ValueError):
            fed.basis_points(df)

    def test_buffer_and_holiday(self):
        dates=pd.DatetimeIndex(["2025-06-18","2025-06-20"])
        times=["2025-06-18 08:44","2025-06-18 08:45","2025-06-18 15:30"]
        got=fed.eligibility(times,dates)
        self.assertEqual(list(got),[dates[0],dates[1],dates[1]])

    def test_insufficient_session_coverage(self):
        dates=pd.DatetimeIndex(["2025-06-18"])
        with self.assertRaises(ValueError):
            fed.eligibility(["2025-06-18 15:30"],dates)

    def test_saved_ledger(self):
        df=pd.read_csv(fed.REPORT/"ledger.csv",index_col="release_date")
        x=df.loc["2022-11-01":]
        self.assertEqual(len(x),30)
        self.assertEqual(x.loc["2025-06-18","forecast_date"],"2025-06-20")
        self.assertTrue((x.forecast_date.to_numpy()>x.index).all())
        self.assertTrue(x.contract.eq("SOFR").all())
        self.assertTrue(x.press_conference.eq(1).all())
        np.testing.assert_allclose(x.statement_bp+x.press_bp,x.path_bp,atol=1e-8)
        np.testing.assert_allclose(x[["ed1_bp","ed2_bp","ed3_bp","ed4_bp"]].mean(axis=1),x.path_bp,atol=1e-8)
        self.assertAlmostEqual(x.loc["2024-09-18","mp1_bp"],-11.875)
        self.assertAlmostEqual(x.loc["2026-06-17","path_bp"],17.5)


if __name__=="__main__":
    unittest.main()
