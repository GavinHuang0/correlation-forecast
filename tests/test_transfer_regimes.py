"""Cross fitting and time-order checks for regime corrections."""
import unittest
import numpy as np
import pandas as pd

from scripts import forecast_regimes as study


class RegimeChecks(unittest.TestCase):
    def test_no_current_or_future_outcomes_in_projection(self):
        rng = np.random.default_rng(321)
        n = 50
        controls = pd.DataFrame({"constant":np.ones(n), "report":np.arange(n)%3==1}, dtype=float)
        z = pd.DataFrame({"state":rng.normal(size=n)})
        y = pd.Series(rng.normal(size=n))
        train = np.arange(n)<35
        cases = {"test":["state"]}
        a = study.estimates(controls,z,y,train,~train,cases)
        y.loc[~train] += 5000
        b = study.estimates(controls,z,y,train,~train,cases)
        np.testing.assert_array_equal(a["test"],b["test"])
        x = pd.concat([controls,z],axis=1).to_numpy()
        beta = np.linalg.solve(x[train].T@x[train]+np.diag([0.,0.,3.5]), x[train].T@y[train])
        np.testing.assert_allclose(a["test"],x[~train]@beta,rtol=1e-10,atol=1e-12)

    def test_threshold_and_scaler_use_fit_dates(self):
        rng = np.random.default_rng(342)
        f = pd.DataFrame(rng.normal(size=(80,len(study.ALL))),columns=study.ALL)
        for k in study.KEYS:
            f[k] = "A"
        x = pd.DataFrame({"event":np.zeros(80),"day1":np.zeros(80)})
        train = np.arange(80)<50
        a = study.fold_features(f,x,train)
        f.loc[70:,"vix"] = 1e6
        b = study.fold_features(f,x,train)
        pd.testing.assert_frame_equal(a.iloc[:70], b.iloc[:70])
        self.assertTrue(b.vix.iloc[70:].eq(5.).all())

    def test_rotation_is_by_sector_within_each_date(self):
        panel = pd.MultiIndex.from_product(
            [pd.bdate_range("2024-02-01",periods=22),range(5),range(6)],
            names=study.KEYS).to_frame(index=False)
        panel["stock"] = panel.sector*6 + panel.stock
        for name in ["m_mean5","m_mean21","m_pc5","m_sd5","s_mean5","s_sd5","s_pc5",
                     "vix_lag1","vix_change_lag1","sector_lagged_realized_volatility",
                     "lagged_sector_return_dispersion","stock_overnight_return","sector_overnight_return",
                     "loo_var1","loo_ref1","loo_cov1","loo_var5","loo_ref5","loo_var21"]:
            panel[name] = 1.
        panel["s_mean21"] = np.arange(len(panel))*1e-5
        f = study.state(panel,"loo")
        np.testing.assert_allclose(f.rot_excess21.iloc[[0,24,30]], f.excess21.iloc[[6,0,36]])
        np.testing.assert_allclose(f.old_excess21.iloc[600:].to_numpy(), f.excess21.iloc[:60].to_numpy())
        self.assertTrue(f.old_excess21.iloc[:600].isna().all())
