import unittest

import pandas as pd

from scripts import news5i_disclosures as study


class DisclosureClocks(unittest.TestCase):
    def test_ny_follows_daylight_saving_and_preserves_missing(self):
        days = pd.Series(["2025-03-07", "2025-03-10", "2025-11-03", "2025-11-04"])
        hours = pd.Series(["09:00", "09:00", "09:00", None])
        times = study.to_utc(days, hours)
        self.assertEqual(times.dt.hour[:3].tolist(), [14, 13, 14])
        self.assertTrue(pd.isna(times.iat[3]))

    def test_ambiguous_original_and_later_reports(self):
        amendment, (old, _, _) = next(iter(study.REVIEW.items()))
        sample = pd.DataFrame([dict(stock="XOM", cik="a", report_date=1, form="8-K/A",
            accession_no=amendment, accepted_at=2, knowledge_estimated=False, primary_document_url="a")])
        earlier = sample.assign(form="8-K", accession_no=old, accepted_at=1)
        later = earlier.assign(accepted_at=3)
        result = study.amendments(sample, pd.concat([earlier, later]))
        self.assertEqual(result.original.tolist(), [old])
        for unsafe in [later, pd.concat([earlier, earlier.assign(accession_no="b")])]:
            with self.assertRaises(ValueError):
                study.amendments(sample, unsafe)

    def test_minute_boundaries(self):
        data = pd.DataFrame(dict(seconds_from_minute=[-1, 0, 59, 60, 1800, None], stock="A",
                                 published_before=True, sec_buffered=True, accepted_at=1, cutoff=2))
        x = study.summarize(data)
        self.assertEqual(x["minute_known"], 5)
        self.assertEqual(x["sec_earlier_minute"], 1)
        self.assertEqual(x["sec_same_minute"], 2)
        self.assertEqual(x["sec_later_minute"], 2)
        self.assertEqual(x["sec_30min_from_start"], 1)
