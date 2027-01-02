"""Small checks for industry-isolated training and validation-only selections."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import industry_base as base


class IndustryBaseTests(unittest.TestCase):
    def test_industry_blocks_keep_all_keys_in_order(self):
        panel = pd.DataFrame({"sector":["A","B"]*6,
                 "forecast_date":pd.date_range("2019-01-01",periods=6).repeat(2)})
        parts = [panel.index[i:i+4] for i in range(0,12,4)]
        splits = list(base.local_blocks(panel,*parts,"forecast_date"))
        self.assertEqual([s[0] for s in splits],["A","B"])
        for sector, *blocks in splits:
            for ids, original in zip(blocks,parts):
                self.assertEqual(ids.tolist(),original[panel.loc[original,"sector"].eq(sector)].tolist())
        for k in range(3):
            joined = [i for block in splits for i in block[k+1]]
            self.assertEqual(sorted(joined),parts[k].tolist())

    def test_industry_rejects_overlapping_validation(self):
        d = pd.DataFrame({"sector":["X"]*6,
                          "forecast_date":pd.date_range("2019-01-01",periods=6)})
        d["end"] = d.forecast_date
        d.loc[3,"end"] = d.forecast_date.loc[4]
        with self.assertRaisesRegex(ValueError,"Incomplete labels"):
            list(base.local_blocks(d,d.index[:2],d.index[2:4],d.index[4:],"end"))
        d["sector"] = ["X","X","Y","Y","X","X"]
        with self.assertRaisesRegex(ValueError,"Industry missing"):
            list(base.local_blocks(d,d.index[:2],d.index[2:4],d.index[4:],"forecast_date"))

    def test_validation_weight_uses_archived_grid_and_stable_tie_break(self):
        tree, linear = np.array([0.,1.,0.]), np.array([1.,0.,1.])
        self.assertEqual(base.select_blend(.74*tree+.26*linear,tree,linear),.75)
        self.assertEqual(base.select_blend(tree,tree,tree),0.)

    def test_five_local_and_fixed_penalty_refit(self):
        x = np.linspace(-1,1,100)
        train = pd.DataFrame({"x":x,"y":.5*x+.2})
        valid = train.iloc[::3]
        te = pd.DataFrame({"x":[-3.,0.,3.]})
        (a,b,c),meta = base.five(train,valid,te,["x"],"y",{"alpha":1.})
        self.assertLess(meta["local_alpha"],meta["fixed_alpha"])
        np.testing.assert_array_equal(a,c)
        self.assertGreater(a[-1]-a[0],2.)
        np.testing.assert_allclose(b,.2)

    def test_one_tuned_blend_and_full_local_search(self):
        rng = np.random.default_rng(4876)
        x = rng.normal(size=150)
        d = pd.DataFrame({"x":x,"y":.5*x+rng.normal(size=150)*.1})
        cfg = {"max_depth":2,"learning_rate":.05}
        fixed = (dict(selected_candidate=dict(config=cfg,candidate_id=0),final_n_estimators=5,
                      elastic_net_parameters_for_ensemble=dict(alpha=.001,l1_ratio=.5)),.5)
        settings = dict(base.CONF["rung_3"],candidate_configs=[cfg],n_estimators=8,early_stopping_rounds=2)
        with patch.dict(base.CONF,rung_3=settings):
            (a,b,c),meta = base.one(d[:100],d[100:130],d[130:][["x"]],["x"],"y",fixed)
        self.assertTrue(np.isfinite([a,b,c]).all())
        self.assertEqual(len(a),20)
        self.assertIn(meta["local_weight"],settings["ensemble_weights_on_xgboost"])
        self.assertEqual(meta["fixed_weight"],.5)
        self.assertLessEqual(meta["local_trees"],8)


if __name__=="__main__":
    unittest.main()
