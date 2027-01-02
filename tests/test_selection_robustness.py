"""4C aggregation checks, including overlapping stress outcomes."""
import unittest
import numpy as np
import pandas as pd

from scripts.selection_robustness import DATE, omissions, scores, spring_masks


class Robustness(unittest.TestCase):
    def test_overlap_removes_earlier_starts(self):
        d=pd.DataFrame({DATE:pd.to_datetime(["2025-03-17","2025-03-21","2025-04-11","2025-04-14"]),
                        "end_date":pd.to_datetime(["2025-03-21","2025-03-27","2025-04-17","2025-04-18"])})
        origin,overlap=spring_masks(d)
        self.assertEqual(origin.tolist(),[False,False,True,False])
        self.assertEqual(overlap.tolist(),[False,True,True,False])

    def test_omit_whole_groups(self):
        d=pd.DataFrame({"current":[1.,3.,8.,4.],"other":[4.,1.,4.,1.]})
        groups=np.array(["a","b","a","c"])
        result=omissions(d,groups)
        np.testing.assert_allclose(result["current"],0)
        for k in np.unique(groups):
            kept=d.loc[groups!=k].sum()
            self.assertAlmostEqual(result.loc[k,"other"],100*(1-kept.other/kept.current))
        with self.assertRaises(ValueError):
            omissions(d,np.zeros(4))

    def test_episode_size_and_exclusions(self):
        dates=pd.date_range("2025-01-01",periods=8)
        d=pd.DataFrame({DATE:dates,"end_date":dates+pd.Timedelta(days=1),"stock":list("ab")*4,
            "sector":list("ab")*4,"fold":list("aaaabbbb"),"target":"example","change":.2,
            "jump":[False,True,True,False,False,False,True,False],"episode":[-1,1,1,1,1,1,2,2]})
        e=pd.DataFrame({"current":np.ones(8),"registered":np.full(8,2.),"other":[3.,0.,0.,3.,1.,1.,2.,1.]})
        masks=[(g,k,d[c]!=k,d.loc[d[c]!=k,DATE].nunique()) for g,c in
            [("omit_half","fold"),("omit_stock","stock"),("omit_sector","sector")] for k in "ab"]
        _,a,b=scores(d,e,masks)
        row=a[(a.model=="other")&(a.episode==1)].iloc[0]
        self.assertEqual(row.dates,2)
        self.assertAlmostEqual(row.omit_windows,100*(1-7/4))
        self.assertAlmostEqual(row.other_jumps,-300.)
        self.assertAlmostEqual(b.set_index("model").loc["other","episode_balanced"],-100.)


if __name__=="__main__":
    unittest.main()
