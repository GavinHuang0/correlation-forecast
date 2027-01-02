import unittest
import numpy as np
import pandas as pd

from scripts import news5h_eval as ev, news5h_features as f, news5h_placebo as placebo


def universe(n=80):
    return pd.MultiIndex.from_product([pd.bdate_range("2024-01-01",periods=n),
                    list("ABCDE"),list(range(6))],names=f.KEY).to_frame(index=False).assign(
        stock=lambda d:d.sector+d.stock.astype(str))


class DesignTests(unittest.TestCase):
    def test_lag_only_window(self):
        x=np.arange(70,dtype=float).reshape(-1,1,1)
        excess,scaled=f.prior_center(x)
        self.assertTrue((excess[:63]==0).all())
        self.assertEqual(excess[63].item(),63-np.arange(63).mean())
        self.assertEqual(excess[65].item(),65-np.arange(2,65).mean())
        self.assertAlmostEqual(scaled[65].item(),32/np.arange(2,65).std())
        x[66:]+=40
        newer,_=f.prior_center(x)
        np.testing.assert_array_equal(newer[:66],excess[:66])
        self.assertAlmostEqual(newer[66].item(),excess[66].item()+40)
        self.assertAlmostEqual(newer[67].item(),excess[67].item()+40-40/63)

    def test_unique_sector_and_common(self):
        grid=universe(1)
        links=grid.iloc[[0,1,6]].assign(extract_id=["one","one","two"],weight=[.6,.7,.5])
        broad=grid.iloc[[0]].assign(extract_id="one",weight=.3)
        counts=f.log_counts(grid,links,broad)
        self.assertAlmostEqual(counts.loc[0,"sector_count"],np.log1p(.7))
        self.assertAlmostEqual(counts.loc[0,"issuer"],np.log1p(.6))
        self.assertEqual(counts.loc[2,"issuer"],0.)
        self.assertAlmostEqual(counts.loc[25,"market"],np.log1p(.3))
        pieces=f.components(grid,counts)
        self.assertAlmostEqual(pieces.stock_gap[0],np.log1p(.6)-np.log1p(.7)/5)
        self.assertAlmostEqual(pieces.sector_gap[0],np.log1p(.7)-np.log1p(.5)/4)
        self.assertAlmostEqual(pieces.common[15],(np.log1p(.7)+np.log1p(.5))/5)
        self.assertAlmostEqual(pieces.sector_gap.sum(),0.)
        np.testing.assert_allclose(pieces.stock_gap.groupby(grid.sector).sum(),0.,atol=1e-12)
        with self.assertRaises(ValueError):
            f.log_counts(grid,pd.concat([links,links]),broad)

    def test_lag_and_placebo(self):
        grid=universe()
        n=f.validate_grid(grid)
        counts=grid[f.KEY].assign(issuer=np.arange(len(grid))**2,market=0.,sector_count=0.)
        levels=f.activity(grid,counts)
        for c in f.b.FIELDS:levels[c]=np.arange(len(grid))
        x,sets=f.blocks(grid,levels,"direct",True)
        now=x[sets["direct_combined"]].to_numpy().reshape(n,30,-1)
        lag=x[sets["direct_lag"]].to_numpy().reshape(n,30,-1)
        np.testing.assert_array_equal(now[63:-1],lag[64:])
        for kind,_,i in placebo.draws(n,3):
            if kind=="past":
                self.assertTrue(((i//30)[64*30:]>=63).all())
                self.assertTrue((i[64*30:]//30<np.arange(64*30,len(i))//30).all())
                np.testing.assert_array_equal(grid.stock.iloc[i].values,grid.stock)
            else:
                self.assertTrue((grid.stock.iloc[i].values!=grid.stock.values).all())
                np.testing.assert_array_equal(grid.sector.iloc[i].values,grid.sector)
                np.testing.assert_array_equal(grid.forecast_date.iloc[i].values,grid.forecast_date)

    def test_forecast_uses_completed_labels_only(self):
        n=200
        days=pd.bdate_range("2024-01-01",periods=n)
        p=pd.DataFrame(dict(forecast_date=days,end_date=days+pd.offsets.BDay(4),protected=False))
        p.loc[170,"protected"]=True
        plan,log=ev.monthly_plan(p,np.arange(n)>=64)
        for train,test in plan:
            self.assertGreaterEqual(train.min(),64)
            self.assertNotIn(170,train)
            self.assertNotIn(170,test)
            self.assertLess(p.end_date.iloc[train].max(),p.forecast_date.iloc[test].min())
        rng=np.random.default_rng(19)
        x=rng.normal(size=(n,3))
        y=rng.normal(size=n)
        first=ev.correction(x,y,plan)
        tr,te=plan[0]
        y[tr[-1]+1:]+=1000.
        np.testing.assert_array_equal(first[te],ev.correction(x,y,plan)[te])
        self.assertEqual(first[170],0.)
        self.assertTrue((first[:te[0]]==0).all())
        self.assertTrue(log.ready.any())


if __name__=="__main__":
    unittest.main()
