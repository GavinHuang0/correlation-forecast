"""Placebo partitions preserve original data and match local forecasting rules."""
import unittest

import numpy as np
import pandas as pd

from scripts import industry_placebo as p


class PlaceboTests(unittest.TestCase):
    @staticmethod
    def panel():
        return pd.DataFrame([(f"industry{i}",f"symbol{i}{j}") for i in range(5)
                              for j in range(6)],columns=["sector","stock"])

    def test_deterministic_balanced_partitions(self):
        panel = self.panel()
        original = panel.copy()
        mapping = p.groups(panel)
        pd.testing.assert_frame_equal(mapping,p.groups(pd.concat([panel.iloc[::-1],panel])))
        pd.testing.assert_frame_equal(panel,original)
        pd.testing.assert_frame_equal(mapping[["sector","stock"]],original)
        for seed in p.SEEDS:
            tab = pd.crosstab(mapping.sector,mapping[f"mix{seed}"])
            self.assertEqual(tab.shape,(5,5))
            self.assertTrue(tab.isin([1,2]).all().all())
            self.assertTrue(tab.sum().eq(6).all())
            self.assertTrue(tab.sum(axis=1).eq(6).all())

    def test_missing_or_duplicated_names_rejected(self):
        panel = self.panel()
        with self.assertRaises(ValueError):
            p.groups(panel.iloc[1:])
        panel.loc[0,"stock"] = panel.stock.iloc[-1]
        with self.assertRaises(ValueError):
            p.groups(panel)

    def test_group_tuning_matches_local_lasso(self):
        data = pd.DataFrame({"x":np.linspace(-2.,2.,80)})
        data["y"] = .2+.6*data.x
        args = (data.iloc[:40],data.iloc[40:60],data.iloc[60:][["x"]],["x"],"y")
        pred,params = p.fit(*args,None)
        (separate,_,_),meta = p.base.five(*args,dict(alpha=.1))
        np.testing.assert_array_equal(pred,separate)
        self.assertEqual(params["alpha"],meta["local_alpha"])


if __name__=="__main__":
    unittest.main()
