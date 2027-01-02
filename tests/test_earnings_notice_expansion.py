"""Check source priority, midnight availability and revision handling."""
import unittest

import pandas as pd

from scripts import earnings_notice_expansion as expansion
from scripts.earnings_asof import schedule_flags


def rows(*evidence):
    return expansion.prepare(pd.DataFrame([
        dict(stock="MRK", notice_date=notice, scheduled_date=scheduled, kind=kind,
             release_session=session, source_url="https://example.org/" + str(i), detail="Dated source")
        for i, (notice, scheduled, kind, session) in enumerate(evidence)]))


class NoticeExpansionTests(unittest.TestCase):
    def test_audit_preserves_gaps_and_misses_and_uses_latest_revision(self):
        data = rows(("2025-04-01", "2025-04-24", "preview", "unknown"),
                    ("2025-04-10", "2025-04-25", "issuer", "pre-market"),
                    ("2025-07-10", "2025-07-24", "issuer", "unknown"))
        events = pd.DataFrame({
            "stock": ["MRK"] * 3, "quarter": pd.period_range("2025Q1", periods=3, freq="Q"),
            "reported_date": ["2025-02-10", "2025-04-25", "2025-07-25"], "session": "pre-market",
            "publication_time_et": None, "publication_url": None,
        })
        audit = expansion.coverage_by_report(events, data[expansion.FIELDS].iloc[::-1])
        self.assertEqual(audit.status.tolist(), ["no advance date", "date and session", "date mismatch"])

    def test_archived_quarters_have_prior_evidence(self):
        raw = pd.concat([pd.read_csv(path, dtype=str) for path in expansion.INPUTS], ignore_index=True)
        releases = expansion.usable(expansion.prepare(raw))
        periods = pd.period_range("2023Q1", "2026Q2", freq="Q")
        expected = {(stock, q) for stock in expansion.NINE for q in periods}
        self.assertEqual(set(zip(releases.stock, releases.quarter)), expected)
        plans = releases.dropna(subset=["planned_time_et"])
        self.assertTrue(plans.kind.eq("issuer").all())
        self.assertEqual(plans.stock.value_counts().to_dict(), {"JNJ": 14, "UNP": 14, "SLB": 14})

    def test_call_is_never_a_release(self):
        data = rows(("2025-03-01", "2025-04-24", "call", "unknown"))
        self.assertTrue(expansion.usable(data).empty)
        with self.assertRaises(ValueError):
            rows(("2025-03-01", "2025-04-24", "call", "pre-market"))

    def test_next_local_midnight_including_spring_clock_change(self):
        data = rows(("2025-03-08", "2025-04-24", "issuer", "unknown"),
                    ("2025-03-09", "2025-04-25", "issuer", "unknown"))
        self.assertEqual(data.available_at_utc.tolist(), ["2025-03-09T05:00:00Z", "2025-03-10T04:00:00Z"])
        with self.assertRaises(ValueError):
            rows(("2025-04-24", "2025-04-24", "preview", "unknown"))

    def test_keep_early_preview_until_issuer_speaks(self):
        data = rows(("2025-04-01", "2025-04-10", "preview", "pre-market"),
                    ("2025-04-08", "2025-04-18", "issuer", "pre-market"),
                    ("2025-04-09", "2025-04-11", "preview", "pre-market"))
        selected = expansion.usable(data)
        self.assertEqual(selected.scheduled_date.tolist(), ["2025-04-10", "2025-04-18"])
        self.assertEqual(expansion.usable(data, False).scheduled_date.tolist(), ["2025-04-18"])
        flags = schedule_flags(selected, pd.bdate_range("2025-04-01", "2025-04-30"), 5)
        self.assertIn((pd.Timestamp("2025-04-08"), "MRK"), flags)
        self.assertNotIn((pd.Timestamp("2025-04-09"), "MRK"), flags)

    def test_timing_supplement_needs_same_date_and_both_sources(self):
        data = rows(("2025-04-02", "2025-04-24", "issuer", "unknown"))
        extra = rows(("2025-04-21", "2025-04-24", "preview", "pre-market"))
        flags = expansion.augment_timing(data, extra)
        self.assertEqual(flags.release_session.tolist(), ["unknown", "pre-market"])
        self.assertEqual(flags.available_at_utc.iloc[-1], "2025-04-22T04:00:00Z")
        earlier = rows(("2025-03-30", "2025-04-24", "preview", "pre-market"))
        self.assertEqual(expansion.augment_timing(data, earlier).available.min(), data.available.iloc[0])
        wrong = rows(("2025-04-21", "2025-04-25", "preview", "pre-market"))
        with self.assertRaises(ValueError):
            expansion.augment_timing(data, wrong)

    def test_timing_supplement_cannot_reinstate_cancelled_dates(self):
        data = rows(("2025-04-01", "2025-04-24", "issuer", "unknown"),
                    ("2025-04-08", "2025-04-25", "issuer", "pre-market"))
        old = rows(("2025-04-21", "2025-04-24", "preview", "pre-market"))
        self.assertEqual(len(expansion.augment_timing(data, old)), 2)


if __name__ == "__main__":
    unittest.main()
