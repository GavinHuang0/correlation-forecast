"""Contract tests for training-only membership weights."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts import expansion_fit, weight_similarity as similarity


class SimilarityTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.date_range("2021-01-04", periods=40, freq="B")
        self.fold = dict(train_start=self.days[0], train_end=self.days[19],
                         validation_start=self.days[20], validation_end=self.days[29],
                         test_start=self.days[30], test_end=self.days[39])
        self.spec = SimpleNamespace(response_column="y", persistence_column="lag", target_end_column="end")
        records = []
        for i, day in enumerate(self.days):
            x = (i - 7.5)/8
            targets = {f"O{k}": x for k in range(6)}
            targets.update(A=x, B=1.1*x, C=x+4., D=-x)
            for name, y in targets.items():
                records.append(dict(forecast_date=day, stock=name, sector="first", lag=0., y=y,
                                    end=day + pd.offsets.BDay(4)))
        self.panel = pd.DataFrame(records)
        self.orig = self.panel.stock.str.startswith("O")
        self.tr, _, _ = expansion_fit.blocks(self.panel, self.spec, self.fold, self.orig)

    def test_purged_before_validation_and_blind_to_later_outcomes(self):
        expected = similarity.rules(self.panel, self.spec, self.tr, self.orig)
        self.assertEqual({r["matched_dates"] for r in expected[1]}, {16})
        self.assertEqual({r["last_label"] for r in expected[1]}, {str(self.days[19].date())})
        future = self.panel.copy()
        # Include the four train-origin labels crossing the validation boundary.
        future.loc[future.end >= self.days[20], "y"] = np.nan
        self.assertEqual(expected, similarity.rules(future, self.spec, self.tr, self.orig))
        truncated = self.panel.loc[self.tr]
        self.assertEqual(expected, similarity.rules(truncated, self.spec, self.tr, self.orig.loc[self.tr]))

    def test_components_and_weight_totals(self):
        weights, records = similarity.rules(self.panel, self.spec, self.tr, self.orig)
        self.assertEqual(weights["near"], dict(A=1., B=1., C=0., D=0.))
        self.assertEqual(weights["rank"], dict(A=.875, B=.625, C=.375, D=.125))
        self.assertEqual([sum(w.values()) for w in weights.values()], [2., 2.])
        a,b,c,d = records
        self.assertAlmostEqual(a["distance"], 0.)
        self.assertAlmostEqual(b["scale_distance"], .1/2.1)
        self.assertAlmostEqual(c["level_distance"], 4/(4+.9375))
        self.assertAlmostEqual(d["spearman"], -1.)
        self.assertTrue(all(0 <= row["distance"] <= 1 for row in records))

    def test_missing_addition_or_original_removes_same_date_for_everyone(self):
        for name in ("O0", "B"):
            p = self.panel.copy()
            p.loc[(p.stock==name) & p.forecast_date.eq(self.days[1]), "y"] = np.nan
            remaining = self.tr[p.forecast_date[self.tr] != self.days[1]]
            result = similarity.rules(p,self.spec,self.tr,self.orig)
            self.assertEqual(result, similarity.rules(p,self.spec,remaining,self.orig))
            self.assertTrue(all(row["matched_dates"] == 15 for row in result[1]))

    def test_neutral_constant_series_stable_ties_and_one_day_horizon(self):
        self.spec.target_end_column = None
        p = self.panel.assign(y=0.)
        tr,_,_ = expansion_fit.blocks(p,self.spec,self.fold,self.orig)
        expected = similarity.rules(p,self.spec,tr,self.orig)
        self.assertEqual([r["stock"] for r in expected[1]],list("ABCD"))
        self.assertTrue(all(r["spearman"]==0 and r["matched_dates"]==20 for r in expected[1]))
        self.assertEqual(expected,similarity.rules(p,self.spec,tr[::-1],self.orig))

    def test_no_cross_industry_influence(self):
        other = self.panel.assign(stock="Z"+self.panel.stock, sector="second", y=-self.panel.y)
        data = pd.concat([self.panel,other],ignore_index=True)
        orig = pd.concat([self.orig,self.orig],ignore_index=True)
        tr,_,_ = expansion_fit.blocks(data,self.spec,self.fold,orig)
        weights,records = similarity.rules(data,self.spec,tr,orig)
        self.assertEqual(len(records),8)
        self.assertEqual(records[:4],similarity.rules(self.panel,self.spec,self.tr,self.orig)[1])
        self.assertEqual({k for k,v in weights["near"].items() if v==1.},{"A","B","ZA","ZB"})

    def test_inconsistent_horizon_rejected(self):
        p = self.panel.copy()
        p.loc[0,"end"] = p.loc[1,"end"] + pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError,"horizons"):
            similarity.rules(p,self.spec,self.tr,self.orig)
