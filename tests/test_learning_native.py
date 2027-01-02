"""Clock, clipping and blindness to future outcomes in native learning curves."""
import unittest
from unittest.mock import patch

import pandas as pd
import numpy as np

from scripts import learning_native as native


class NativeLearningTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.Series(pd.date_range("2017-12-28","2022-06-30"))
        self.tr = self.dates.index[self.dates.lt("2022-01-01")]
        self.va = self.dates.index[self.dates.ge("2022-01-01")]
        self.fold = dict(train_start="2017-12-28",test_start="2022-07-01")

    def test_half_year_validation_included_in_window(self):
        idx, start, clipped = native.clip(self.dates,self.tr,self.va,self.fold,1)
        self.assertEqual(start,pd.Timestamp("2021-07-01"))
        self.assertEqual(self.dates[idx].min(),start)
        self.assertEqual(self.dates[idx].max(),pd.Timestamp("2021-12-31"))
        self.assertFalse(clipped)

    def test_first_five_year_fold_is_truncated_to_all(self):
        idx,start,clipped = native.clip(self.dates,self.tr,self.va,self.fold,5)
        self.assertEqual(start,pd.Timestamp("2017-07-01"))
        self.assertTrue(clipped)
        idx2,stored,clipped2 = native.clip(self.dates,self.tr,self.va,self.fold,"all")
        self.assertEqual(stored,pd.Timestamp("2017-12-28"))
        self.assertFalse(clipped2)
        pd.testing.assert_index_equal(idx,idx2)

    def test_reject_empty_fit_or_outside_validation(self):
        with self.assertRaisesRegex(ValueError,"No training rows"):
            native.clip(self.dates,self.tr[:50],self.va,self.fold,1)
        with self.assertRaisesRegex(ValueError,"Validation outside"):
            native.clip(self.dates,self.tr,self.tr[:50],self.fold,1)

    def test_test_labels_are_unused(self):
        rng = np.random.default_rng(47)
        x = rng.standard_normal(240)
        d = pd.DataFrame(dict(x=x,y=x**2+0.1*rng.standard_normal(len(x))))
        tr,va,te = d[:150],d[150:190],d[190:]
        for short in (True,False):
            with patch.dict(native.TREE,n_estimators=15,early_stopping_rounds=3):
                a,ma = native.estimate(tr,va,te[["x"]],["x"],"y",short)
                b,mb = native.estimate(tr,va,te.assign(y=1e4),["x"],"y",short)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(ma,mb)
            self.assertTrue(np.isfinite(a).all())
            self.assertLessEqual(ma["trees"],15)


if __name__=="__main__":
    unittest.main()
