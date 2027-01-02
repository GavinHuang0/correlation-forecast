"""Regression checks for rolling regular-session inputs and the paired replay."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts import peer_core_transform as transform


class PeerCoreTests(unittest.TestCase):
    def test_regular_session_features_use_only_prior_dates(self):
        dates = pd.bdate_range("2025-06-02", periods=28)
        rho = pd.Series(np.linspace(.10, .80, len(dates)))
        data = pd.DataFrame({"forecast_date": dates, "stock": "A",
                             "target_loo_t1_realized_covariance": rho,
                             "target_loo_t1_stock_realized_variance": 1.,
                             "target_loo_t1_benchmark_realized_variance": 1.})
        for feature, length in zip(transform.RTH, (1, 5, 21), strict=True):
            data[feature] = rho.shift().rolling(length).mean()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calendar.json"
            path.write_text(json.dumps({"sessions": [{"date": str(x.date())} for x in dates]}))
            audit = transform.check_regular_session_lags(data.drop(index=2), path)
            self.assertEqual(audit["loo_rth_rc_m"]["comparable_rows"], 4)
            data.loc[23, "loo_rth_rc_w"] = rho.rolling(5).mean().iloc[23]
            with self.assertRaisesRegex(ValueError, "loo_rth_rc_w"):
                transform.check_regular_session_lags(data, path)

    def test_replay_detects_changed_prediction(self):
        data = pd.DataFrame([dict(fold="fold_09", stock="A", sector="B",
                                  forecast_date=pd.Timestamp("2024-01-02"),
                                  actual_fisher_z=.5, actual_correlation=np.tanh(.5),
                                  raw_ols=.4, raw_lasso=.6)])
        archive = pd.concat([data.assign(target=transform.TARGET, model="core22_" + kind,
                                         predicted_fisher_z=data["raw_" + kind])
                             for kind in ("ols", "lasso")], ignore_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.parquet"
            archive.to_parquet(path)
            self.assertEqual(transform.verify_archive(data, path), {"ols": 0., "lasso": 0.})
            with self.assertRaises(AssertionError):
                transform.verify_archive(data.assign(raw_lasso=.5), path)
