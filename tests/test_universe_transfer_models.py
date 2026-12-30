"""Timing, variable-size rankings and transfer checks against the 2026 H1 archive."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from scripts import universe_transfer_models as models


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.cfg = models._locked(2)
        self.cfg["predictors"] = models._locked(3)["predictors"]

    @staticmethod
    def rows(n, sector, date, fold):
        start = pd.Timestamp(date)
        i = np.arange(n, dtype=float)
        return pd.DataFrame({
            "fold": fold, "sector": sector, "benchmark": "ETF" + sector,
            "stock": [f"{sector}{x:02d}" for x in range(n)],
            "forecast_date": start, "asof_session": start - pd.offsets.BDay(1),
            "end_date": start + pd.offsets.BDay(4),
            "rolling_beta": 1 + i / 100, "return_divergence": .01 * i,
            "persistence_correlation": .5, "predicted_correlation": .5 - .01 * i,
        })

    def history(self):
        panel = pd.concat([self.rows(6, "s", start, fold) for start, fold in
                           [("2025-07-01", "fold_12"), ("2026-01-05", "fold_13")]], ignore_index=True)
        features = models.data.features(self.cfg, "pairwise_logit", "B") + self.cfg["predictors"]["extra"]
        for key in features:
            if key not in panel:
                panel[key] = 0.
        panel["divergence_x_persistence"] = panel.return_divergence * panel.persistence_correlation
        panel["predicted_correlation_change"] = panel.predicted_correlation - panel.persistence_correlation
        panel["divergence_x_change"] = panel.return_divergence * panel.predicted_correlation_change
        return panel.assign(day_beta=panel.rolling_beta, day_target=panel.return_divergence,
                            night_target=panel.return_divergence * 2)

    def test_ensemble_uses_only_raw_inputs_in_row_order(self):
        frame = self.rows(3, "x", "2026-07-01", "fold_14")
        for key in models.CORRELATION_FEATURES:
            frame[key] = 1.
        frame["premarket_volume"] = [0., np.nan, 9.]
        frame["target_etf_t2_fisher_z"] = np.inf
        tree, linear = Mock(), Mock()
        tree.predict.return_value = np.array([1., 2., 3.])
        linear.predict.return_value = np.array([-1., 0., 1.])
        fit = models.CorrelationFit(tree, linear, .25, models.FOLD)
        rho = models.predict_correlation(fit, frame)
        np.testing.assert_allclose(rho, np.tanh([-.5, .5, 1.5]))
        for learner in (tree, linear):
            inputs = learner.predict.call_args.args[0]
            self.assertEqual(tuple(inputs.columns), models.CORRELATION_FEATURES)
            np.testing.assert_allclose(inputs.premarket_volume, [0., np.nan, np.log(10.)])
        with self.assertRaisesRegex(ValueError, "before forecast"):
            models.predict_correlation(fit, frame.assign(asof_session=frame.forecast_date))
        with self.assertRaisesRegex(ValueError, "core"):
            models.predict_correlation(fit, frame.assign(etf_rc_w=np.nan))

    def test_unseen_stocks_and_unequal_sizes_are_scored_within_sector(self):
        panel = self.history()
        fitted, cal, audit = models._fit_spread(panel, self.cfg, models.FOLD)
        json.dumps(audit, allow_nan=False)
        self.assertEqual(cal.train_rows.tolist(), [6, 6])
        self.assertEqual(cal.valid_rows.tolist(), [6, 6])
        test = pd.concat([self.rows(n, name, "2026-07-01", "fold_14")
                          for n, name in ((10, "a"), (7, "b"), (4, "c"), (2, "d"))], ignore_index=True)
        scores = models.predict_spread(fitted, test)
        noisy = test.iloc[::-1].assign(day_target=999., night_target=-999., actual_return=np.inf)
        pd.testing.assert_frame_equal(scores, models.predict_spread(fitted, noisy))
        np.testing.assert_allclose(scores.groupby(["model", "sector"]).day_raw.mean(), 0., atol=1e-14)
        pairs = models.candidates(scores, cal, .02, self.cfg)
        self.assertEqual(pairs.long.tolist(), ["a09", "b06", "c03", "d01"] * 2)
        self.assertTrue(pairs.short.str.endswith("00").all())
        self.assertEqual(pairs.size_net.gt(0).sum(), 6)
        np.testing.assert_allclose((pairs.size_net * pairs.gross_factor).groupby(pairs.model).sum(), .08)
        with self.assertRaisesRegex(ValueError, "evaluation dates"):
            models.predict_spread(fitted, test.assign(forecast_date=pd.Timestamp("2026-06-30"),
                                                       asof_session=pd.Timestamp("2026-06-29")))

    def test_fit_purge_and_zero_edge_fallback(self):
        panel = self.history()
        out = panel.copy()
        out.loc[0, "end_date"] = pd.Timestamp("2026-01-05")
        with self.assertRaisesRegex(ValueError, "boundary"):
            models._fit_spread(out, self.cfg, models.FOLD)
        panel.loc[panel.fold.eq("fold_13"), ["day_target", "night_target"]] *= -1
        fitted, cal, _ = models._fit_spread(panel, self.cfg, models.FOLD)
        self.assertTrue(cal.recent_fallback.all())
        scores = models.predict_spread(fitted, self.rows(8, "x", "2026-07-01", "fold_14"))
        self.assertTrue(scores.recent_weight.eq(.5).all())
        pairs = models.candidates(scores, cal, .02, self.cfg)
        self.assertTrue(pairs.expected_gross.eq(0).all())
        self.assertTrue(pairs.expected_net.lt(0).all())

    @unittest.skipUnless(models.ARCHIVE.exists() and
                         Path("outputs/spread_return/v6/primary/candidates.parquet").exists(),
                         "Requires archived model inputs")
    def test_prior_vintage_reproduces_v6_pairs_and_budgets(self):
        prior = pd.read_parquet("outputs/spread_return/v6/primary/candidates.parquet")
        panel = pd.read_parquet(models.ARCHIVE)
        fold = models.data._folds(self.cfg)[-1]
        history = panel[panel.fold.lt(fold["name"])]
        fitted, cal, _ = models._fit_spread(history, self.cfg, fold)
        scores = models.predict_spread(fitted, panel[panel.fold.eq(fold["name"])])
        pairs = models.candidates(scores, cal, .02, self.cfg)
        keys = ["model", "forecast_date", "sector"]
        expected = prior[prior.fold.eq(fold["name"])].set_index(keys).sort_index()
        actual = pairs.set_index(keys).sort_index()
        pd.testing.assert_frame_equal(actual, expected[actual.columns],
                                      check_exact=False, atol=1e-12, rtol=0.)

    @unittest.skipUnless(Path("data/features/quant/training_v2/modeling_panel.parquet").exists() and
                         Path("outputs/quant_training/v2/rung_03/t2_etf/predictions.parquet").exists(),
                         "Requires archived T2 panel and forecasts")
    def test_prior_t2_vintage_reproduces_archived_correlation_forecasts(self):
        paths = models._locked(1)["inputs"]
        protocol = models.common.load_protocol(Path(paths["quant_protocol"]))
        fold = protocol["folds"][-1]
        panel = models.common.load_panel(Path(paths["quant_panel"]))
        historical = panel[panel.forecast_date.lt(fold["test_start"])]
        fitted, audit = models._fit_ensemble(historical, protocol, fold, "cpu")
        self.assertEqual(audit["validation_last_label"], "2025-12-31")
        archive = pd.read_parquet(paths["forecasts"])
        keys = ["stock", "sector", "benchmark", "forecast_date"]
        expected = archive[archive.model.eq("elastic_xgboost_ensemble") & archive.fold.eq(fold["name"])]
        test = expected[keys].merge(panel[keys + ["asof_session", *models.CORRELATION_FEATURES]],
                                    on=keys, how="left", validate="one_to_one")
        predicted = models.predict_correlation(fitted, test)
        np.testing.assert_allclose(predicted, expected.predicted_correlation, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
