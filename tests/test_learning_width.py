"""Nested cyclic membership and matched-loss checks."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import learning_width as native


class WidthTests(unittest.TestCase):
    def setUp(self):
        self.panel = pd.DataFrame({"sector":np.repeat(list("ABCDE"),6),
                                   "stock":[f"S{k:02}" for k in range(30)]})

    def test_nested_cyclic(self):
        a = native.orders(self.panel)
        b = native.orders(self.panel.iloc[::-1])
        for width in [2,4]:
            selected = []
            for i in range(6):
                sub = native.names_for(a,width,i)
                selected.extend(sub)
                np.testing.assert_array_equal(sub,native.names_for(b,width,i))
                self.assertTrue(set(sub).issubset(set(native.names_for(a,4,i))))
                tally = self.panel[self.panel.stock.isin(sub)].groupby("sector").size()
                self.assertTrue(tally.eq(width).all())
            self.assertTrue(pd.Series(selected).value_counts().eq(width).all())
        with self.assertRaises(ValueError):
            native.orders(self.panel.iloc[1:])

    def test_loss_ratios_keep_dates(self):
        d = self.panel.merge(pd.DataFrame({"forecast_date":pd.date_range("2025-01-02",periods=23)}),how="cross")
        d = d.merge(pd.DataFrame({"width":[2,4,6]}),how="cross")
        d["target"],d["fold"] = "t1_loo","fold_11"
        for col in [m+"_"+k for m in native.KINDS for k in ["z","rho"]]:
            d[col] = 10-d.width
        s = native.gains(d)
        x = s[(s.start==2)&(s.end==6)]
        self.assertEqual(len(x),6)
        np.testing.assert_allclose(x[["gain","lo","hi"]],50.)
        with self.assertRaisesRegex(ValueError,"support"):
            native.gains(d.iloc[1:])

    def test_reference_matches_labels_and_blends_in_fisher_space(self):
        d = self.panel.assign(fold="fold_10",forecast_date=pd.Timestamp("2024-08-05"),
                              target="t1_etf",actual_fisher_z=.4,actual_correlation=np.tanh(.4))
        widths = pd.concat([d.assign(width=w) for w in [2,4]],ignore_index=True)
        p = d.assign(pooled_all=.2,separate_all=1.4)
        with patch.object(native.pd,"read_parquet",return_value=p):
            out = native.reference("t1_etf",widths)
            six = out.loc[out.width.eq(6)]
            np.testing.assert_allclose(six.partial_z, (.5-.4)**2)
            np.testing.assert_allclose(six.partial_rho, (np.tanh(.5)-np.tanh(.4))**2)
            widths.loc[0,"actual_fisher_z"] = -.4
            with self.assertRaises(AssertionError):
                native.reference("t1_etf",widths)


if __name__=="__main__":
    unittest.main()
