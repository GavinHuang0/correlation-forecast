import unittest

import pandas as pd

from scripts import news5i_vendors as vendor


class VendorArchive(unittest.TestCase):
    def test_pinned_order_keeps_earliest_text(self):
        d = pd.DataFrame(dict(commit=[2, 1, 2, 1], captured=[1, 1, 2, 1],
                              url=["a","a","b","b"], signature=["A","A","B2","B1"]))
        first, stats = vendor.combine([d])
        self.assertEqual(first.set_index("url").signature.to_dict(), {"a":"A", "b":"B1"})
        self.assertEqual(stats.repeated_urls.tolist(), [0, 2])
        self.assertEqual(stats.different_text.tolist(), [0, 1])
        self.assertEqual(stats.different_insertion_time.tolist(), [0, 1])

    def test_cutoff_and_commit_are_distinct(self):
        dates = pd.DatetimeIndex(["2026-03-06", "2026-03-09", "2026-03-10"])
        d = pd.DataFrame(dict(captured=pd.to_datetime(["2026-03-06T13:59:59Z", "2026-03-09T13:00:00Z"]),
                              commit=pd.to_datetime(["2026-03-06T14:00:00Z", "2026-03-09T13:00:01Z"]),
                              title=["NVIDIA raises guidance", "Budget report"]))
        data = vendor.identify(d, dates)
        self.assertEqual(data.day.tolist(), [dates[0],dates[2]])
        self.assertEqual(data.commit_day.tolist(), [dates[1],dates[2]])
        self.assertIn("NVDA", data.matches.iat[0])
        self.assertFalse(data.named.iat[1])

    def test_reject_clock_reversal(self):
        days = pd.DatetimeIndex(["2026-03-09", "2026-03-10"])
        d = pd.DataFrame(dict(captured=[pd.Timestamp("2026-03-09T13:01:00Z")],
                              commit=[pd.Timestamp("2026-03-09T12:00:00Z")], title=["News"]))
        with self.assertRaises(ValueError):
            vendor.identify(d, days)
