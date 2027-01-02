"""Independent checks on 1E sample rules, weighted preprocessing and event definitions."""
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from scripts import adapt_stress as scoring, adapt_stress_ridge as fits
from scripts.adapt_stress_omit import retained
from scripts.adapt_stress_market import aftershock,outcomes


class StressTests(unittest.TestCase):
    def test_clusters_reset_or_overlap(self):
        grid = np.arange(21)
        lag,ids = aftershock(grid,np.isin(grid,[2,5,13,16]),grid!=15,5)
        self.assertEqual(ids[2],ids[5])
        np.testing.assert_array_equal(lag[6:12],[0,0,0,0,1,2])
        self.assertTrue(ids[13]!=ids[5] and ids[16]!=ids[13])
        self.assertEqual(lag[15],-1)

    def test_missing_market_data_excluded_on_both_sides(self):
        dates = pd.bdate_range("2022-01-03",periods=30,name="forecast_date")
        products = np.stack([np.eye(3)]*len(dates))
        products[10,1,2] = np.nan
        m = outcomes(dates,products,["a","a","b"],5)
        self.assertFalse(m.jump.any())
        expected = (np.arange(30)>=5)&(np.arange(30)<=25)
        expected[6:16] = False
        np.testing.assert_array_equal(m.observed,expected)

    def test_market_increase_and_aftershock(self):
        dates = pd.bdate_range("2020-06-08",periods=30,name="forecast_date")
        cov = np.stack([np.eye(3)]*30)
        cov[8] = .8*np.eye(3)+.2
        out = outcomes(dates,cov,["a","a","b"],1)
        self.assertEqual(out.jump.sum(),1)
        self.assertTrue(out.jump.iloc[8])
        self.assertAlmostEqual(out.change.iloc[8],.2)
        self.assertEqual(out.after.iloc[9],1)
        other = outcomes(dates,cov,["a","a","b"],5)
        self.assertFalse(other.observed[dates.get_loc("2020-06-30")])

    def test_ablation_overlap_and_session_weight(self):
        calendar = pd.bdate_range("2018-11-01","2021-04-01")
        start = pd.DatetimeIndex(["2019-12-30","2020-04-06","2020-06-30","2020-07-01"])
        end = calendar[calendar.get_indexer(start)+4]
        result = fits.history(start,end,calendar,pd.Timestamp("2021-01-01"))
        np.testing.assert_array_equal(result["omit20"],[0.,0.,0.,1.])
        np.testing.assert_array_equal(result["omit20"],retained(start,end,2020))
        self.assertAlmostEqual(result["h126"][2]/result["h126"][3],2.**(-1/126))
        with self.assertRaises(ValueError):
            fits.history(start,end,calendar,pd.Timestamp("2020-07-02"))

    def test_weighted_ridge_reproduction(self):
        rng = np.random.default_rng(43)
        x = rng.normal(size=(131,6))
        y = rng.normal(size=131)
        x[1::5,2] = np.nan
        w = rng.uniform(.1,2,size=105)
        w[::7] = 0.
        raw = fits.design(x,y)
        actual,penalty = fits.fit(raw[:80],raw[80:105],raw[105:],w[None,:80],w[None,80:])
        def forecast(cut,stop,alpha):
            means = np.ma.average(np.ma.masked_invalid(x[:cut]),axis=0,weights=w[:cut]).filled(0.)
            fill = np.where(np.isnan(x),means,x)
            scaler = StandardScaler().fit(fill[:cut],sample_weight=w[:cut])
            xx = scaler.transform(fill)
            m = Ridge(alpha=alpha*w[:cut].sum()).fit(xx[:cut],y[:cut],sample_weight=w[:cut])
            return m.predict(xx[cut:stop])
        selected = min(fits.grid.GRID,key=lambda a:np.square(forecast(80,105,a)-y[80:105]).sum())
        self.assertEqual(selected,penalty[0])
        np.testing.assert_allclose(actual[:,0],forecast(105,131,selected),rtol=0,atol=1e-10)

    def test_episode_scores_cluster_and_preserve_duration(self):
        panel = pd.DataFrame(dict(jump=[True,True,False,True,True],episode=[1,1,-1,2,2]))
        loss = np.array([[1.,1.],[3.,1.],[300.,90.],[1.,1.],[1.,2.]])
        out = scoring.episode_scores(panel,loss,["full","new"],{},"z")[0]
        self.assertEqual(out["episodes"],2)
        self.assertEqual(out["wins"],1)
        self.assertAlmostEqual(out["gain"],100/6)
        self.assertAlmostEqual(out["omit_min"],-50.)
        self.assertAlmostEqual(out["omit_max"],50.)


if __name__=="__main__":
    unittest.main()
