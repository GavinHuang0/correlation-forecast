"""Synthetic design, aggregation and interaction checks for 1C."""
from collections import Counter
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.learning_verify import direct
from scripts import weight_history_grid as w


class JointHistoryTests(unittest.TestCase):
    def test_eight_is_mean_of_losses_on_both_scales(self):
        p = np.array([[.3,.1],[1.,-1.],[-1.,1.],[-.1,-.3]])
        data = dict(w.paired_losses(p,np.zeros(2),np.zeros(2)))
        np.testing.assert_allclose(data["z"]["8"],[1.,1.])
        np.testing.assert_allclose(data["rho"]["8"],np.tanh(1.)**2)
        np.testing.assert_allclose(data["z"]["6"],[.09,.01])

    def test_all_primary_width_and_history_arms(self):
        tasks = list(w.comparisons())
        self.assertEqual(len(tasks),len(set(tasks)))
        counts = Counter(t[0] for t in tasks)
        self.assertEqual(counts["width"],2*3*5)
        self.assertEqual(counts["history"],4*3*3)
        self.assertTrue(all(t[-1]=="6" for t in tasks if t[0]=="width"))

    def test_sector_masks_are_complementary(self):
        # Membership metadata only. No forecast or price data required.
        names,masks = w.samples()
        self.assertEqual(names.nunique(),50)
        np.testing.assert_equal(masks.sum(1),[30,40,40,50])
        np.testing.assert_equal(masks[1]&masks[2],masks[0])
        np.testing.assert_equal(masks[1]|masks[2],masks[-1])

    def test_paired_interaction_and_segment_arithmetic(self):
        # Doubling stocks helps by 30% on a short sample and 10% on a long one.
        key = dict(target="t1_etf",sector="Industry",extended=False)
        base = pd.DataFrame([dict(key,forecast_date=pd.Timestamp("2025-04-01")+pd.Timedelta(days=i),
                              fold=w.WINDOWS[i//2],jump=(i%2==0)) for i in range(8)])
        base["end_date"] = base.forecast_date
        for m in w.MODELS:
            for a in w.AGES:
                for width in w.WIDTHS:
                    value = 10. if width=="6" else 9. if a=="all" else 7.
                    base[f"z_{m}_{a}_{width}"] = value*np.arange(1,9)
        weights = np.stack([np.roll(np.arange(1,9),i) for i in range(8)])
        scores,interactions,segments = w.evidence(base,"z",(weights,weights))
        np.testing.assert_allclose(interactions.difference_pp,20.)
        np.testing.assert_allclose(interactions.lo,20.)
        np.testing.assert_allclose(interactions.hi,20.)
        subset = scores.query("family=='width' and years=='all'")
        np.testing.assert_allclose(subset.gain,10.)
        np.testing.assert_allclose(subset.wins,4)
        jump = segments.query("segment=='jump' and width=='10' and years=='all'")
        np.testing.assert_allclose(jump.mse,36.)
        np.testing.assert_allclose(jump.gain_vs_six_same_history,10.)

    def test_missing_subsets_rejected(self):
        with self.assertRaises(ValueError):
            dict(w.paired_losses(np.zeros((3,8)),np.ones(8),np.ones(8)))

    @unittest.skipUnless((w.DATA/"t2_etf.parquet").exists(),"Requires completed 1C panel")
    def test_direct_1c_five_year_independent_refit(self):
        """Compare each width to a direct sklearn solve on one held-out half."""
        panel = w.ex.panel()
        spec = next(spec for spec in w.ex.ft.core.target_specs() if spec.name=="t2_etf")
        fold = next(f for f in w.ex.base.FOLDS if f["name"]=="fold_10")
        groups = w.ex.designs()
        a,b,c = w.ex.blocks(panel,spec,fold,panel.stock.isin(groups["6"]))
        a = a[panel.forecast_date.loc[a].ge("2019-07-01")]
        archive = pd.read_parquet(w.DATA/"t2_etf.parquet")
        ref = archive[archive.fold.eq(fold["name"])].reset_index(drop=True)
        pd.testing.assert_frame_equal(panel.loc[c,w.ex.ft.KEYS].reset_index(drop=True),ref[w.ex.ft.KEYS])
        matrix,_,cols = w.ex.ft.matrices(panel,spec)["brief"]
        x = matrix[cols].to_numpy(float)
        y = matrix[spec.response_column].to_numpy(float)
        sectors = panel.sector.to_numpy()
        target = matrix[spec.correlation_column].to_numpy(float)
        with threadpool_limits(limits=1):
            for width in w.FITTED:
                selected = panel.stock.isin(groups[width]).to_numpy()
                left,right = (idx[selected[idx]].to_numpy() for idx in (a,b))
                pooled = direct(x,y,left,right,c)
                local = np.full(len(c),np.nan)
                for sector in np.unique(sectors):
                    mask = sectors==sector
                    local[mask[c]] = direct(x,y,left[mask[left]],right[mask[right]],c[mask[c]])
                blended = .75*pooled+.25*local
                np.testing.assert_allclose((blended-y[c])**2,ref[f"z_partial_5_{width}"],rtol=0,atol=1e-10)
                np.testing.assert_allclose((np.tanh(blended)-target[c])**2,ref[f"rho_partial_5_{width}"],
                                           rtol=0,atol=1e-10)
