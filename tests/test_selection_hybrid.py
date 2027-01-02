"""Synthetic causal checks for the 4B overnight replay."""
import unittest

import numpy as np
import pandas as pd

from scripts import selection_hybrid as hy


def history():
    rng=np.random.default_rng(147)
    dates=pd.date_range("2024-01-01",periods=25,freq="14D")
    market=pd.DataFrame({hy.DATE:dates,"end_date":dates+pd.Timedelta(days=4),
                         "fold":np.repeat(["fold_09",*hy.ind.WINDOWS],5)})
    for c in hy.shock.PRICE+hy.shock.PRE+hy.shock.PATH+hy.shock.BREADTH:
        market[c]=rng.normal(size=len(market))
    stocks=market[[hy.DATE,"end_date","fold"]].loc[market.index.repeat(6)].reset_index(drop=True)
    stocks["sector"]=np.tile(["a"]*3+["b"]*3,len(dates))
    stocks["extended"]=stocks.index%6==1
    for c in hy.shock.SECTOR+hy.shock.STOCK+["actual_fisher_z","test"]:
        stocks[c]=rng.normal(size=len(stocks))
    return stocks,market


class HybridTests(unittest.TestCase):
    def test_no_same_fold_feedback(self):
        d,m=history()
        for t in ("t1_loo","t2_etf"):
            ref,logs=hy.correction(t,d,m,"test")
            poisoned=d.copy()
            poisoned.loc[d.fold.eq(hy.ind.WINDOWS[-1]),"actual_fisher_z"]=1e7
            repeat,_=hy.correction(t,poisoned,m,"test")
            pd.testing.assert_frame_equal(ref,repeat,check_exact=True)
            self.assertTrue(all(a["last_label"]<a["first_test"] for a in logs))
            self.assertGreater(ref.abs().sum().min(),0.)

    def test_earnings_never_enter_or_receive_adjustment(self):
        d,m=history()
        ref,_=hy.correction("t2_loo",d,m,"test")
        d.loc[d.extended,"actual_fisher_z"]=10000.
        repeat,_=hy.correction("t2_loo",d,m,"test")
        pd.testing.assert_frame_equal(ref,repeat,check_exact=True)
        test=d.loc[d.fold.isin(hy.ind.WINDOWS),"extended"].to_numpy()
        self.assertTrue(repeat.loc[test].eq(0.).all().all())

    def test_expiring_same_day_is_unavailable(self):
        _,m=history()
        m.loc[4,"end_date"]=m.loc[5,hy.DATE]
        train,test=hy.split(m,"fold_10")
        self.assertEqual(train.sum(),4)
        self.assertFalse(train[4])
        self.assertEqual(test.sum(),5)

    def test_reject_reverse_label(self):
        _,m=history()
        m.loc[5,"end_date"]=m.loc[5,hy.DATE]-pd.Timedelta(days=1)
        with self.assertRaises(ValueError):
            hy.split(m,"fold_10")


if __name__=="__main__":
    unittest.main()
