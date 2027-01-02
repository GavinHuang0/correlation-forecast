"""Release sessions are dated revisions of the same calendar, never backfilled."""
import unittest

import pandas as pd

from scripts import earnings_session_completion as study


def announcement(notice, date="2025-03-20", session="post-market"):
    return dict(stock="MU", notice_date=notice, scheduled_date=date, release_session=session,
                source_url="https://example.org/" + notice, kind="preview", detail="Dated event")


def old_notice():
    row = dict(announcement("2025-02-20", session="unknown"), kind="issuer")
    return study.experiment.prepare(pd.DataFrame([row]), stocks={"MU"})


class EarningsSessionTests(unittest.TestCase):
    def test_preview_cannot_change_date_or_existing_session(self):
        for source in [announcement("2025-03-10", date="2025-03-21"),
                       announcement("2025-03-10", session="unknown"),
                       announcement("2025-03-20"),
                       dict(announcement("2025-03-10"), kind="call", release_session="unknown")]:
            with self.assertRaises(ValueError):
                study.match_updates(old_notice(), pd.DataFrame([source]))
        with self.assertRaises(ValueError):
            study.match_updates(old_notice().assign(release_session="pre-market"),
                                pd.DataFrame([announcement("2025-03-10")]))

    def test_tied_activation_preserves_session_and_old_date_cutoff(self):
        old = old_notice()
        update = study.match_updates(old, pd.DataFrame([announcement("2025-02-01")]))
        merged = study.combine(old, update)
        self.assertEqual(merged.available.nunique(), 1)
        self.assertEqual(merged.available.iloc[0], old.available.iloc[0])
        self.assertEqual(study.latest(merged).release_session.item(), "post-market")

    def test_late_preview_cannot_change_earlier_five_day_decision(self):
        old = old_notice()
        updates = study.match_updates(old, pd.DataFrame([announcement("2025-03-18")]))
        self.assertEqual(updates.available_at_utc.item(), "2025-03-19T04:00:00Z")
        calendar = study.combine(old, updates)
        days = pd.bdate_range("2025-03-01", "2025-03-31")
        one = study.ea.schedule_flags(calendar, days, 1)
        five = study.ea.schedule_flags(calendar, days, 5)
        self.assertIn((pd.Timestamp("2025-03-14"), "MU"), five)
        self.assertNotIn((pd.Timestamp("2025-03-20"), "MU"), one)
        self.assertIn((pd.Timestamp("2025-03-21"), "MU"), one)

    def test_history_blocks_recent_and_conflicting_reports(self):
        history = pd.DataFrame({
            "stock": "MU", "reported_date": pd.to_datetime([
                "2024-02-12", "2024-05-17", "2024-08-14", "2024-11-25", "2025-02-01", "2025-03-20"]),
            "session": ["pre-market"] * 4 + ["post-market"] * 2,
        })
        inferred = study.historical_timing(old_notice(), history)
        self.assertEqual(inferred.release_session.item(), "pre-market")
        history.loc[1, "session"] = "post-market"
        self.assertEqual(study.historical_timing(old_notice(), history).release_session.item(), "unknown")

    def test_previous_event_uses_only_previous_exchange_session(self):
        days = pd.to_datetime(["2025-05-23", "2025-05-27", "2025-05-28", "2025-05-29"])
        names = ["forecast_date", "stock"]
        notice = pd.MultiIndex.from_tuples([(days[0], "BA"), (days[-1], "MU")], names=names)
        filings = pd.MultiIndex.from_tuples([(days[1], "MPC")], names=names)
        flags = study.previous_events([("timed", notice, None)], filings, days)["timed"]
        self.assertEqual(set(flags), {(days[1], "BA"), (days[2], "MPC")})

    def test_reviewed_sessions(self):
        raw = pd.concat([pd.read_csv(p, dtype=str) for p in study.INPUTS], ignore_index=True)
        entries = study.experiment.prepare(raw, stocks=set(study.STOCKS))
        self.assertEqual(entries.stock.value_counts().to_dict(), {"BA": 9, "EOG": 2, "MPC": 10, "MU": 9})
        self.assertFalse(entries.duplicated(study.KEYS).any())
        self.assertFalse(entries.release_session.eq("unknown").any())
        self.assertTrue(entries.kind.eq("preview").all())


if __name__ == "__main__":
    unittest.main()
