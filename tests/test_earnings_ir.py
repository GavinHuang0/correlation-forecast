"""Check issuer notice extraction and the reviewed schedule without network access."""
import csv
import unittest
from datetime import date

from scripts import earnings_ir as ir


class IssuerNotices(unittest.TestCase):
    def test_release_is_not_call(self):
        example = (
            "May 5, 2022 First quarter 2023 Friday, April 14, 2023 at 8:30 a.m. "
            "Second quarter 2023 Friday, July 14, 2023 at 8:30 a.m. "
            "Results will be released at approximately 6:45 a.m. ET"
        )
        items = list(ir.parse("JPM", example))
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0][2:], ("06:45", "BMO", "08:30"))

    def test_date_only_and_call_only(self):
        example = ("April 3, 2024 will release its financial results "
                   "on Wednesday, April 24. Call that day at 10:30 a.m. ET")
        self.assertEqual(next(ir.parse("BA", example))[2:], ("", "unknown", "10:30"))
        self.assertEqual(list(ir.parse("BA", example.split("will release")[1])), [])

    def test_available_next_local_midnight(self):
        for month, utc_hour in ((1, "05"), (7, "04")):
            row = ir.make_row("ABC", "", "", date(2024, month, 1), date(2024, 9, 3), "", "AMC", "")
            self.assertEqual(row["available_at_utc"], f"2024-{month:02d}-02T{utc_hour}:00:00Z")
        with self.assertRaises(ValueError):
            ir.make_row("ABC", "", "", date(2024, 1, 5), date(2024, 1, 5), "", "AMC", "")

    def test_snapshot_contains_revisions(self):
        with (ir.REPORT / "schedule.csv").open(encoding="utf-8") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(len(rows), 220)
        self.assertEqual(len({r["ticker"] for r in rows}), 13)
        self.assertTrue(all(r["notice_date"] < r["scheduled_date"] <= "2026-06-30" for r in rows))
        self.assertEqual([r["scheduled_date"] for r in rows
                          if r["ticker"] == "C" and r["scheduled_date"].startswith("2026-01")],
                         ["2026-01-13", "2026-01-14"])


if __name__ == "__main__":
    unittest.main()
