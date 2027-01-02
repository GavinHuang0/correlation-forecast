"""No current outcomes or earnings-window overrides for large-gap corrections."""
import unittest

import numpy as np
import pandas as pd

from scripts import residual_gap as g


class TestGap(unittest.TestCase):
    def setUp(self):
        self.folds = g.b.study.cal.TEST
        n = len(self.folds)
        self.p = pd.DataFrame(dict(stock=list("ABCDEF")*n, sector="s", target="t2_etf",
                                   forecast_date=pd.date_range("2024-01-02",periods=n,freq="10B").repeat(6),
                                   fold=np.repeat(self.folds, 6), extended=[False,True,False,False,True,False]*n,
                                   baseline=.5, actual_fisher_z=.4))
        self.p["end_date"] = self.p.forecast_date + pd.Timedelta(days=6)
        self.x = self.p[g.KEYS].copy()
        self.x["specific"] = np.tile([np.log(2.),1.,np.nan,0.,0.,0.],n)

    def test_flags_and_placebo_are_aligned(self):
        x = g.flags(self.x.sample(frac=1, random_state=5))
        self.assertEqual(set(x.stock[x.large]), {"A","B"})
        self.assertEqual(set(x.stock[x.wrong]), {"D","E"})
        with self.assertRaisesRegex(ValueError, "six distinct"):
            g.flags(self.x.iloc[:-1])

    def test_expected_loss_matches_all_permitted_single_shifts(self):
        p = self.p.iloc[:6].copy()
        prob = g.matched_probability(p,p.stock.eq("A"))
        np.testing.assert_allclose(prob, [.25,0.,.25,.25,0.,.25])
        errors = np.arange(6)/10
        expected = (1-prob)*errors**2 + prob*(errors+g.SHIFT)**2
        alternatives = [(errors+g.SHIFT*(p.stock==s))**2 for s in "ACDF"]
        np.testing.assert_allclose(expected,np.mean(alternatives,axis=0))
        with self.assertRaisesRegex(ValueError,"Protected"):
            g.matched_probability(p,p.stock.eq("B"))

    def test_shrinkage_and_protection(self):
        q, rows = g.predict(self.p,g.flags(self.x),"baseline")
        self.assertAlmostEqual(rows[0]["shift"],-.1/61)
        self.assertTrue(q.loc[q.fold.eq(self.folds[0]),g.MODELS].eq(.5).all().all())
        self.assertTrue(q.loc[self.p.extended,g.MODELS].eq(.5).all().all())
        self.assertTrue(q.loc[q.gap_wrong.ne(.5),"stock"].eq("D").all())
        self.assertTrue(q.loc[q.gap_fixed.ne(.5),"stock"].eq("A").all())
        self.p.loc[self.p.fold.eq(self.folds[-1]) | self.p.extended, "actual_fisher_z"] = 5.
        pd.testing.assert_frame_equal(q,g.predict(self.p,g.flags(self.x),"baseline")[0])
        self.p.loc[0,"end_date"] = self.p.forecast_date.iloc[6]
        with self.assertRaisesRegex(ValueError,"Unobserved"):
            g.predict(self.p,g.flags(self.x),"baseline")
