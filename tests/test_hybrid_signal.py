"""Information cutoff, hybrid attribution and replay checks for experiment 12."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from scripts import hybrid_signal as signal
from scripts import session_hedge_data as hedge
from scripts import universe_transfer_models as models


class HybridSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Synthetic history ends before the first signal's open. Only dates
        # with a fully observed historical holding can enter hedge.build().
        cls.sessions = pd.bdate_range(end=signal.ENTRY, periods=180)
        sector = np.repeat(list("ABCDE"), 15)
        i = np.arange(75)
        j = i // 15
        names = pd.DataFrame({
            "stock": [f"s{x}" for x in i], "sector": sector, "benchmark": ["etf" + s for s in sector],
            "rolling_beta": 1 + .001*i, "return_divergence": (j + 1) * (i % 15) / 100,
            "persistence_correlation": (5 - j) * (i % 15) / 100,
        })
        for field in models.CORRELATION_FEATURES:
            names[field] = .1
        cls.raw = pd.concat([names.assign(forecast_date=cls.sessions[k], asof_session=cls.sessions[k-1])
                             for k in (-7, -1)], ignore_index=True)
        symbols = sorted(set(names.stock) | set(names.benchmark))
        index = pd.MultiIndex.from_product([cls.sessions[:-1], symbols], names=["trade_date", "symbol"])
        rng = np.random.default_rng(19)
        cls.prices = index.to_frame(index=False).assign(
            open=rng.uniform(95, 105, len(index)), close=rng.uniform(95, 105, len(index)))
        fold = dict(models.FOLD, test_end=str(signal.EXIT.date()))
        replay = cls.raw.iloc[:75].assign(fold=fold["name"], predicted_correlation=0.)
        cls.reference, _ = hedge.build(replay, cls.prices, cls.sessions[:-1], "fixed")
        estimator = Mock()
        estimator.predict.side_effect = lambda x: np.zeros(len(x))
        cls.corr = models.CorrelationFit(estimator, estimator, .5, fold)
        params = {}
        for model, field in (("A", "return_divergence"), ("B", "predicted_correlation_change")):
            fit = {"features": [field], "scale": [1.], "coefficients": [1.]}
            params[model] = {"medians": {}, "recent_weight": .5, "fits": {"day": fit, "night": fit},
                             "scales": {"day": 1., "night": 1.}}
        cls.model = models.SpreadFit(params, fold)
        cls.cal = pd.DataFrame(dict(fold=fold["name"], model=["A", "B"], recent_fallback=False,
                                    day_edge=.01, night_edge=.01))
        cls.cfg = models._locked(2)

    def audit(self, **updates):
        args = dict(raw=self.raw, prices=self.prices, sessions=self.sessions, model=self.model,
                    corr=self.corr, calibration=self.cal, cfg=self.cfg, exit_date=signal.EXIT,
                    reference_panel=self.reference)
        return signal.run(**{**args, **updates})

    def test_unscored_hybrid(self):
        selected, checks = self.audit()
        json.dumps(checks, allow_nan=False)
        self.assertEqual(checks["replay_rows"], 75)
        self.assertEqual(checks["selections"], 9)
        self.assertFalse(checks["scored"])
        self.assertTrue(selected.end_date.eq(signal.EXIT).all())
        self.assertFalse({"day_target", "actual_return", "stock_units"} & set(selected))
        books = {k: v.reset_index(drop=True) for k, v in selected.groupby("model")}
        self.assertEqual(books["A"].sector.tolist(), list("EDC"))
        self.assertEqual(books["B"].sector.tolist(), list("ABC"))
        pd.testing.assert_series_equal(books["A"].sector, books["H"].sector)
        pd.testing.assert_series_equal(books["A"].expected_net, books["H"].expected_net)
        self.assertTrue(books["H"].long.eq(books["A"].short).all())
        self.assertTrue(books["H"].short.eq(books["A"].long).all())
        np.testing.assert_allclose(books["H"].hedge, -books["A"].hedge)
        np.testing.assert_allclose((2 + selected.hedge.abs()) * selected.entry_weight, .10 / 3)

    def test_signal_ignores_unavailable_marks_and_outcomes(self):
        expected, _ = self.audit()
        invalid = self.prices.tail(80).assign(trade_date=signal.ENTRY, open=np.nan, close=-1.)
        observed, _ = self.audit(prices=pd.concat([self.prices, invalid], ignore_index=True),
                                 reference_panel=self.reference.assign(actual_return=np.nan))
        pd.testing.assert_frame_equal(expected, observed)
        with self.assertRaisesRegex(ValueError, "pre-open"):
            self.audit(raw=self.raw.assign(actual_return=0.))

    def test_cancel_required_input_and_reject_wrong_timing_or_replay(self):
        raw = self.raw.copy()
        raw.loc[raw.index[-1], "rolling_beta"] = np.nan
        selected, checks = self.audit(raw=raw)
        self.assertTrue(selected.empty)
        self.assertEqual(checks["status"], "cancelled")
        with self.assertRaisesRegex(ValueError, "exit"):
            self.audit(exit_date="2027-01-04")
        with self.assertRaisesRegex(ValueError, "previous session"):
            self.audit(raw=self.raw.assign(asof_session=self.sessions[0]))
        with self.assertRaises(AssertionError):
            self.audit(reference_panel=self.reference.assign(gap_5=0.))

    @unittest.skipUnless(Path("outputs/spread_return/v10/fixed_panel.parquet").exists(),
                         "Requires experiment 10 price archive")
    def test_archived_session_predictors(self):
        def load(name):
            return pd.read_parquet(Path("outputs/spread_return/v10") / (name + ".parquet"))

        panel = signal.preopen(load("features"), load("prices"), pd.DatetimeIndex(load("sessions").session))
        reference = load("fixed_panel")
        pd.testing.assert_frame_equal(panel[signal.LAGGED], reference[signal.LAGGED],
                                      check_exact=False, atol=1e-12, rtol=0.)


if __name__ == "__main__":
    unittest.main()
