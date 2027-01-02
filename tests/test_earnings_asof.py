"""Tests for release revisions, the forecast clock and retrospective source isolation."""
import unittest

import pandas as pd

from scripts import build_earnings_calendar as cal
from scripts import earnings_asof as ea
from scripts import earnings_publication_replay as replay


class CutoffTests(unittest.TestCase):
    def test_publication_needed_before_cutoff_without_using_reaction_date(self):
        closes = pd.DatetimeIndex(["2024-04-12 16:00", "2024-04-15 16:00", "2024-04-16 16:00"], tz=cal.ET)
        events = pd.DataFrame({"stock": list("ABCD"),
                               "reported_date": ["2024-04-12"] + ["2024-04-15"] * 3,
                               "publication_time_et": ["16:15", "08:47", "09:00", None]})
        day = pd.Timestamp("2024-04-15")
        self.assertEqual(set(replay.published_by_cutoff(events, closes, 0)), {(day, "A"), (day, "B")})
        self.assertEqual(set(replay.published_by_cutoff(events, closes, 30)), {(day, "A")})

    def test_known_schedule_retires_guesses_only_after_availability(self):
        days = pd.bdate_range("2024-04-01", "2024-04-30")
        notices = pd.DataFrame({
            "stock": ["A"], "release_session": ["post-market"],
            "scheduled": pd.to_datetime(["2024-04-12"]),
            "available": pd.DatetimeIndex(["2024-04-09 09:00"], tz=cal.ET),
        })
        nearby = ea.schedule_flags(notices, days, 5, radius=20)
        self.assertNotIn((pd.Timestamp("2024-04-09"), "A"), nearby)
        self.assertIn((pd.Timestamp("2024-04-10"), "A"), nearby)
        self.assertIn((pd.Timestamp("2024-04-16"), "A"), nearby)

    def test_early_close_and_strict_delayed_cutoff(self):
        closes = pd.DatetimeIndex(["2024-11-29 13:00", "2024-12-02 16:00", "2024-12-03 16:00"], tz=cal.ET)
        dates = ["2024-11-29 12:59", "2024-11-29 13:01", "2024-12-02 08:29",
                 "2024-12-02 08:30", "2024-12-02 09:00", "2024-12-02 10:00"]
        filings = pd.DataFrame({"ticker": list("ABCDEF"), "accepted_et": pd.DatetimeIndex(dates, tz=cal.ET)})
        mon = pd.Timestamp("2024-12-02")
        self.assertEqual(set(ea.filing_flags(filings, closes)), {(mon, "B"), (mon, "C")})
        self.assertEqual(set(ea.filing_flags(filings, closes, previous_only=True)), {(mon, "B")})
        self.assertEqual(set(ea.filing_flags(filings, closes, 0)), {(mon, "B"), (mon, "C"), (mon, "D")})
        self.assertEqual(set(ea.filing_flags(filings, closes, 60)), {(mon, "B")})

    def test_filing_across_dst_and_recent_is_strictly_past(self):
        closes = pd.DatetimeIndex(["2024-03-08 16:00", "2024-03-11 16:00", "2024-03-12 16:00"], tz=cal.ET)
        filings = pd.DataFrame({"ticker": ["A", "B"], "accepted_et": pd.to_datetime(
            ["2024-03-08T21:01:00Z", "2024-03-11T12:30:00Z"], utc=True)})
        actual = ea.filing_flags(filings, closes)
        self.assertEqual(set(actual), {(pd.Timestamp("2024-03-11"), "A")})
        recent = ea.recent_flags(actual, closes.tz_localize(None).normalize())
        self.assertEqual(set(recent), {(pd.Timestamp("2024-03-12"), "A")})

    def test_revision_not_used_early_and_old_date_expires(self):
        days = pd.bdate_range("2024-04-01", "2024-04-30")
        notices = pd.DataFrame({
            "stock": ["A", "A"], "release_session": ["pre-market", "post-market"],
            "scheduled": pd.to_datetime(["2024-04-10", "2024-04-12"]),
            "available": pd.DatetimeIndex(["2024-04-01 12:00", "2024-04-08 09:00"], tz=cal.ET),
        })
        flags = ea.schedule_flags(notices, days, 5)
        self.assertIn((pd.Timestamp("2024-04-04"), "A"), flags)
        self.assertIn((pd.Timestamp("2024-04-08"), "A"), flags)
        self.assertIn((pd.Timestamp("2024-04-15"), "A"), flags)
        self.assertEqual(set(ea.schedule_flags(notices, days, 1)), {(pd.Timestamp("2024-04-15"), "A")})
        changed = notices.copy()
        changed.loc[1, "scheduled"] = pd.Timestamp("2024-04-26")
        revised = ea.schedule_flags(changed, days, 5)
        self.assertIn((pd.Timestamp("2024-04-08"), "A"), revised)
        self.assertNotIn((pd.Timestamp("2024-04-09"), "A"), revised)
        self.assertNotIn((pd.Timestamp("2024-04-10"), "A"), revised)

    def test_no_double_count_or_leaking_unknown_session(self):
        days = pd.bdate_range("2024-04-01", "2024-04-30")
        notices = pd.DataFrame({
            "stock": ["A"], "release_session": ["unknown"],
            "scheduled": pd.to_datetime(["2024-04-12"]),
            "available": pd.DatetimeIndex(["2024-04-12 09:00"], tz=cal.ET),
        })
        self.assertEqual(set(ea.schedule_flags(notices, days, 1)), {(pd.Timestamp("2024-04-15"), "A")})
        rows = pd.DataFrame({"filing": [1, 0, 0, 0], "scheduled": [1, 0, 0, 0],
                             "filing_recent": [0, 1, 0, 0], "notice_nearby": [1, 0, 1, 0],
                             "date13": [1] * 4, "date52": [1] * 4})
        ea.update_projections(rows)
        self.assertEqual(rows.observed_or_announced.tolist(), [1, 0, 0, 0])
        self.assertEqual(rows.fallback13.tolist(), [0, 0, 0, 1])
        self.assertEqual(rows.fallback52.tolist(), [0, 0, 0, 1])

    def test_filing_clock_cannot_become_a_release_time(self):
        raw = pd.DataFrame({"stock": ["X"], "raw_date": ["2024-04-11"], "raw_session": ["pre-market"]})
        reviewed = pd.DataFrame({"stock": ["X"], "raw_date": ["2024-04-11"],
                                 "reported_date": ["2024-04-12"], "session": ["post-market"],
                                 "wire_time_et": [None], "evidence": ["EDGAR"]})
        sec = pd.DataFrame({"ticker": ["X"], "accepted_date": ["2024-04-12"],
                            "accepted_et": ["2024-04-12 16:31:00-04:00"], "session": ["after_close"],
                            "sec_url": ["https://www.sec.gov/example"]})
        out = cal.reconcile(raw, reviewed, sec, pd.bdate_range("2024-04-10", "2024-04-17"))
        self.assertEqual(out.reaction_date.item(), "2024-04-15")
        self.assertTrue(out.wire_time_et.isna().all())
        self.assertEqual(out.evidence.item(), sec.sec_url.item())
        with self.assertRaisesRegex(ValueError, "changed"):
            cal.reconcile(raw.assign(raw_date="2024-04-12"), reviewed, sec, pd.bdate_range("2024-04-10", "2024-04-17"))


if __name__ == "__main__":
    unittest.main()
