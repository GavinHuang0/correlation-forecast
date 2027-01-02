"""Check shrinkage algebra, local isolation and the outer partition."""
import unittest

import numpy as np

from scripts import industry_ridge as ir


class IndustryRidgeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.sectors = np.tile(["A","B","C"],36)
        self.x = rng.normal(size=(108,3))
        self.y = self.x[:,0]+self.x[:,1]*(self.sectors=="A")+rng.normal(size=108)*.02
        self.tr, self.va, self.te = np.split(np.arange(108),[60,84])

    def test_training_only_design(self):
        x, v = ir.scale(np.array([[1.,np.nan],[np.nan,1.],[3.,3.]]),np.array([[12.,999.],[np.nan,np.nan]]))
        np.testing.assert_allclose(x.mean(0),[1,0,0],atol=1e-14)
        np.testing.assert_allclose(v[1],[1,0,0])
        self.assertGreater(v[0,1],8)

    def test_joint_equals_explicit_interactions(self):
        s = self.sectors
        tr, te = self.tr, self.te
        x,v = ir.scale(self.x[tr],self.x[te])
        predicted = ir.predict(x,self.y[tr],v,[.25],s[tr],s[te],shared=.1)
        def design(d,groups):
            return np.column_stack([d,*[d*(groups==g)[:,None] for g in "ABC"]])
        xx = design(x,s[tr])
        penalties = np.r_[0.,np.full(3,.1*60),np.full(12,.25*20)]
        beta = np.linalg.solve(xx.T@xx+np.diag(penalties),xx.T@self.y[tr])
        np.testing.assert_allclose(predicted[:,0],design(v,s[te])@beta,atol=1e-13)
        locked = ir.predict(x,self.y[tr],v,[1e13],s[tr],s[te],shared=.1)
        np.testing.assert_allclose(locked,ir.predict(x,self.y[tr],v,[.1]),atol=1e-11)

    def test_other_sector_does_not_affect_separate_fit(self):
        args = self.sectors,self.tr,self.va,self.te
        before,_ = ir.compare(self.x,self.y,*args)
        x,y = self.x.copy(),self.y.copy()
        x[self.sectors!="A",0] = np.nan
        y[self.sectors!="A"] += 5
        after,_ = ir.compare(x,y,*args)
        mask = self.sectors[self.te]=="A"
        np.testing.assert_array_equal(before["separate"][mask],after["separate"][mask])
        self.assertFalse(np.allclose(before["pooled"][mask],after["pooled"][mask]))

    def test_test_labels_do_not_influence_forecasts(self):
        args = self.sectors,self.tr,self.va,self.te
        before,audit = ir.compare(self.x,self.y,*args)
        y = self.y.copy()
        y[self.te] = np.nan
        after,newaudit = ir.compare(self.x,y,*args)
        self.assertEqual(audit,newaudit)
        self.assertEqual(len(audit),5)
        for m in ir.MODELS:
            np.testing.assert_array_equal(before[m],after[m])


if __name__=="__main__":
    unittest.main()
