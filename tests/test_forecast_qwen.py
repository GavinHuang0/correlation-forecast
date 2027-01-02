"""Synthetic tests. No model download, GPU or licensed data required."""

import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from scripts import forecast_qwen_benchmark as benchmark
from scripts import forecast_qwen_extract as extract
from scripts import forecast_qwen_pilot as pilot


class QwenTest(unittest.TestCase):
    def test_group_uses_only_excerpt_and_correct_reverse(self):
        row = dict(headline="Headline", description="x" * 512 + "NEVER", target="NEVER",
                   labels="NEVER", published_at_utc="NEVER", benchmark_split="NEVER")
        canonical, reverse = [extract.question(row, "group", rev) for rev in (False, True)]
        self.assertNotIn("NEVER", canonical + reverse)
        self.assertIn("A. Earnings", canonical)
        self.assertIn("D. Earnings", reverse)
        self.assertEqual(canonical[-512:], "x" * 512)
        self.assertEqual(set(benchmark.GROUP_OF), set(extract.FIELDS["event_family"]))

    def test_incomplete_invalid_and_duplicate_outputs_fail(self):
        row = dict(field="group", article_id="x", scores=[[.1, .3, .2, .4]] * 2,
                   tokens=[118, 118], labels=list(extract.GROUPS))
        for content in ([], [row, row], [dict(row, scores=[[1, 0, 0, 1]] * 2)],
                        [dict(row, article_id="y")], [dict(row, tokens=[1025, 130])]):
            with patch.object(benchmark, "read", return_value=content), self.assertRaises(ValueError):
                benchmark.read_qwen("forecast", {"x"})

    def test_unsupported_classes_and_abstention_in_macro_f1(self):
        draws = np.array([[0, 1, 2], [0, 0, 0]])
        f1, acc = benchmark.score([0, 1, 1], [0, 1, -1], 3, draws)
        np.testing.assert_allclose(f1, [(1 + 2 / 3) / 2, 1])
        np.testing.assert_allclose(acc, [2 / 3, 1])

    def test_stock_signal_keeps_identity_and_handles_empty_days(self):
        scope = pd.MultiIndex.from_product(
            [pd.date_range("2026-01-01", periods=2), ["Tech"], list("ABCDEF")], names=pilot.KEYS
        ).to_frame(index=False)
        scope[pilot.CURRENT] = 0.
        scope.loc[:5, pilot.CURRENT[0]] = -1.
        selected = scope.loc[:5, pilot.KEYS].assign(
            article_id="one", aggregation_weight=1., role=list("IPPPPP"),
            visible=[True] + [False] * 5, earnings=True, preview=False,
        )
        scores = {model: {"one": np.array([[1., 0, 0, 0]] * 2)} for model in pilot.MODELS}
        out = pilot.features(scope, selected, scores)
        self.assertAlmostEqual(out.qwen_0.iloc[0], np.log(2) * 5/6)
        self.assertAlmostEqual(out.qwen_0.iloc[0], out.wrong_stock_0.iloc[5])
        self.assertAlmostEqual(out.qwen_0.sum(), 0)
        self.assertTrue(out.qwen_0.iloc[6:].eq(0).all())
        self.assertTrue(out.qwen_sector_0.iloc[:6].eq(-1).all())
        self.assertTrue(out.qwen_sector_0.iloc[6:].eq(0).all())
        with self.assertRaises(ValueError):
            pilot.features(scope, selected, {"qwen": {}, "flan": scores["flan"]})

    def test_only_matured_labels_allowed_in_monthly_update(self):
        panel = pd.DataFrame(dict(
            forecast_date=pd.to_datetime(["2025-11-14", "2025-11-17", "2025-12-31",
                                          "2026-01-02", "2026-01-30", "2026-02-02"]),
            sector="Tech", stock="A", target="t2_etf", fold="f", actual_correlation=0.,
            predicted_fisher_z=.5, actual_fisher_z=[0., 1., .7, .7, .8, .2],
            signal=[-1., 1., 1., -1., 1., -1.],
        ))
        panel["end_date"] = panel.forecast_date + pd.Timedelta(days=6)
        first = pilot.monthly_forecasts(panel, {"fit": ["signal"]})
        self.assertEqual(first.train_rows.tolist(), [2, 2, 4])
        # The December 31 outcome matures on January 6. Only February can use it.
        panel.loc[2, "actual_fisher_z"] += 10
        second = pilot.monthly_forecasts(panel, {"fit": ["signal"]})
        np.testing.assert_allclose(first.fit.iloc[:2], second.fit.iloc[:2])
        self.assertNotAlmostEqual(first.fit.iloc[-1], second.fit.iloc[-1])


if __name__ == "__main__":
    unittest.main()
