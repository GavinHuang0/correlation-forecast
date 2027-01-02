import unittest

import pandas as pd

from scripts import earnings_flashes as audit


class EarningsFlashTests(unittest.TestCase):
    def setUp(self):
        self.day = "2026-04-30"
        self.record = {
            "id": 1, "source": "sample", "symbols": ["MRK"], "headline": "Merck Reports Q1 Results",
            "created_at": "2026-04-30T12:55:00Z", "updated_at": "2026-04-30T13:05:00Z",
            "url": "https://example.org/reports-quarterly-results",
        }

    def test_observable_timestamp_uses_later_version(self):
        match = audit.flash(self.record, self.day)
        self.assertEqual(match["observed_at_et"], "2026-04-30T09:05:00-04:00")
        self.assertEqual(match["evidence"], "earnings_newsflash")
        self.assertNotIn("wire_time_et", match)

    def test_ambiguous_or_forward_looking_headlines_rejected(self):
        for update in [
            {"symbols": ["MRK", "PFE"]}, {"headline": "Merck KGaA Reports Q1 Results"},
            {"url": "https://example.org/merck-to-announce-quarterly-results"},
            {"updated_at": "2026-05-01T11:00:00Z"},
        ]:
            with self.subTest(update=update):
                self.assertIsNone(audit.flash({**self.record, **update}, self.day))

    def test_scheduled_dates_match_publication_records(self):
        notices = pd.read_csv(audit.PUBLIC / "schedules.csv")
        public = pd.read_csv(audit.PUBLIC / "issuer_minutes.csv")
        merged = notices.merge(
            public, left_on=["stock", "scheduled_date"], right_on=["stock", "reported_date"],
            how="left", validate="one_to_one",
        )
        self.assertTrue((merged.notice_date < merged.scheduled_date).all())
        self.assertTrue(merged.reported_date.notna().all())
        self.assertTrue(merged.wire_time_et.eq("06:30").all())
        self.assertTrue(merged.release_session.eq("pre-market").all())


if __name__ == "__main__":
    unittest.main()
