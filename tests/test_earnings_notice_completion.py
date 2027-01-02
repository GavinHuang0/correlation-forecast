"""Regression checks for the 21 supplemental issuer schedules."""
import unittest

import pandas as pd

from scripts import earnings_notice_completion as study


class CompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.concat([pd.read_csv(p, dtype=str) for p in study.INPUTS], ignore_index=True)
        # An independent fixture gives the gaps by release quarter, without needing the data cache.
        missing = {
            "ABBV": "2024Q1 2024Q2 2024Q3 2024Q4", "AMD": "2024Q4 2025Q4", "BA": "2024Q4",
            "CAT": "2025Q1 2025Q2 2026Q2", "COP": "2024Q1 2024Q2 2024Q3 2025Q1 2025Q3 2025Q4",
            "GILD": "2024Q2 2025Q2 2025Q4", "MS": "2024Q2", "MU": "2025Q1",
        }
        quarters = pd.period_range("2024Q1", "2026Q2", freq="Q")
        cls.old = pd.DataFrame([(s, q) for s in study.cal.stocks() for q in quarters
                                if str(q) not in missing.get(s, "").split()], columns=study.KEYS)
        cls.issuer, cls.timed = study.additions(cls.old, cls.raw)

    def test_all_empty_quarters_have_an_issuer_date(self):
        self.assertEqual(len(self.old), 279)
        self.assertEqual(len(self.issuer), 21)
        self.assertEqual(self.issuer.release_session.eq("unknown").sum(), 2)
        self.assertEqual(self.issuer.stock.nunique(), 8)
        self.assertTrue(self.issuer.available.dt.tz_localize(None).lt(self.issuer.scheduled).all())
        latest = self.timed.sort_values("available").drop_duplicates(study.KEYS, keep="last")
        self.assertEqual(len(latest), 21)
        self.assertFalse(latest.release_session.eq("unknown").any())
        self.assertTrue(self.old.merge(latest, on=study.KEYS).empty)

    def test_cannot_fill_a_different_quarter_or_use_only_a_preview(self):
        wrong = self.raw.copy()
        wrong.loc[wrong.stock.eq("MS"), "scheduled_date"] = "2024-07-01"
        with self.assertRaises(ValueError):
            study.additions(self.old, wrong)
        with self.assertRaises(ValueError):
            study.additions(self.old, self.raw[~(self.raw.stock.eq("MU") & self.raw.kind.eq("issuer"))])

    def test_preview_cannot_move_the_issuer_date(self):
        bad = self.raw.copy()
        bad.loc[bad.stock.eq("BA") & bad.kind.eq("preview"), "scheduled_date"] = "2024-10-24"
        with self.assertRaises(ValueError):
            study.additions(self.old, bad)

    def test_micron_timing_changes_only_after_the_preview(self):
        sessions = pd.bdate_range("2025-03-10", "2025-03-31")
        rows = self.timed[self.timed.stock.eq("MU")]
        one = study.ea.schedule_flags(rows, sessions, 1)
        self.assertNotIn((pd.Timestamp("2025-03-20"), "MU"), one)
        self.assertIn((pd.Timestamp("2025-03-21"), "MU"), one)
        # Before the March 18 preview, a March 20 premarket release was still possible.
        five = study.ea.schedule_flags(rows, sessions, 5)
        self.assertIn((pd.Timestamp("2025-03-14"), "MU"), five)
        self.assertNotIn((pd.Timestamp("2025-03-13"), "MU"), five)


if __name__ == "__main__":
    unittest.main()
