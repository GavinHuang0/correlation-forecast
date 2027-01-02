"""Clock, scope and repeated-report checks for the 5F filing supplement."""
import json
import unittest

import pandas as pd

from scripts import news5_filings as f


class FilingChecks(unittest.TestCase):
    def setUp(self):
        self.days = pd.DatetimeIndex(["2024-07-03", "2024-07-05", "2024-07-08", "2024-07-09"])
        self.closes = pd.DatetimeIndex(["2024-07-03 13:00","2024-07-05 16:00",
                                        "2024-07-08 16:00","2024-07-09 16:00"],tz=f.cal.ET).tz_convert("UTC")

    def assign(self, stamps, *, held=False, exact=False, codes=None, forms=None):
        times = pd.DatetimeIndex(stamps,tz=f.cal.ET).tz_convert("UTC")
        raw = pd.DataFrame(dict(stock="ABC", knowledge_date=times, knowledge_estimated=held,
                                form=forms or "8-K",items_raw=codes or "1.01,9.01",
                                report_date=times.tz_convert(f.cal.ET).date))
        return f.assign(raw,self.days,self.closes,30,exact)

    def test_strict_clock_and_amendment(self):
        result=self.assign(["2024-07-05 08:29:59","2024-07-05 08:30:00","2024-07-05 08:12:00"],
                           forms=["8-K","8-K","8-K/A"])
        self.assertEqual(result.forecast_date.tolist(),list(self.days[1:3]))
        self.assertEqual(result.overnight.tolist(),[True,False])

    def test_special_close(self):
        x=self.assign(["2024-07-03 12:59","2024-07-03 13:01"])
        self.assertEqual(x.overnight_specific.tolist(),[False,True])
        self.assertEqual(x.forecast_date.nunique(),1)

    def test_held_over(self):
        # An estimated 09:30 dissemination on Friday cannot serve Friday morning.
        stamps=["2024-07-05 09:30","2024-07-05 07:00"]
        x=self.assign(stamps,held=[True,False])
        y=self.assign(stamps,held=[True,False],exact=True)
        self.assertEqual(x.forecast_date.tolist(),[self.days[2], self.days[1]])
        self.assertEqual(y.forecast_date.tolist(),[self.days[1]])

    def test_results_take_precedence_and_same_day_flags_collapse(self):
        mixed=f.classify("1.01,2.02,5.02")
        self.assertTrue(mixed["results"])
        self.assertFalse(mixed["specific"] or mixed["other"])
        x=self.assign(["2024-07-05 06:00","2024-07-05 07:00"],codes=["2.02,9.01","5.02"])
        grid=pd.DataFrame(dict(stock="ABC",forecast_date=self.days[1:]))
        g=f.add_flags(grid,x)
        self.assertEqual(len(g),3)
        self.assertEqual(g.any_filing.sum(),1)
        self.assertFalse((g.specific&~g.results).any())
        self.assertTrue(f.classify("5.07,9.01")["other_routine"])
        self.assertTrue(f.classify("7.01,8.01")["broad_disclosure"])

    def test_reconcile_snapshot(self):
        t=pd.read_csv(f.ROOT/"coverage.csv")
        audit=json.loads((f.ROOT/"audit.json").read_bytes())
        self.assertEqual(audit["combined_rows"],59160)
        self.assertEqual(audit["source_results"],audit["exact_earnings_match"])
        self.assertTrue((t.filing_days==t.with_mention+t.increment).all())
        self.assertTrue(t.outside_protected.le(t.outside_results).all())
        self.assertTrue(t.outside_results.le(t.increment).all())
        self.assertEqual(t.query("kind=='overnight_specific' and minutes==30").increment.unique().tolist(),[104])


if __name__=="__main__":
    unittest.main()
