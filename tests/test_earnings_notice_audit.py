import unittest

from scripts.earnings_notice_audit import parse


def wire(stock, author, title, description=""):
    return {
        "publisher": {"name": "GlobeNewswire Inc."},
        "article_url": "https://www.globenewswire.com/news-release/test",
        "id": "example", "tickers": [stock], "author": author,
        "published_utc": "2024-04-09T20:15:00Z", "title": title, "description": description,
    }


class NoticeAuditTests(unittest.TestCase):
    def test_after_close_and_call_are_separate(self):
        record = wire(
            "AMD", "Advanced Micro Devices, Inc.", "AMD to Report Fiscal First Quarter 2024 Financial Results",
            "AMD will report financial results on Apr. 30, 2024, after the close of market. "
            "A conference call starts at 5:00 p.m. ET.",
        )
        kind, notice = parse(record)
        self.assertEqual(kind, "advance_notices")
        self.assertEqual(notice["release_date"], "2024-04-30")
        self.assertEqual(notice["release_session"], "post-market")
        self.assertEqual(notice["scheduled_release_time_et"], "")
        self.assertEqual(notice["call_time_et"], "17:00")
        record["published_utc"] = "2024-04-30T20:15:00Z"
        self.assertIsNone(parse(record))

    def test_call_clock_cannot_supply_release_session(self):
        record = wire(
            "MU", "Micron Technology, Inc.",
            "Micron Technology to Report Fiscal Third Quarter Results on June 26, 2024",
            "Micron announces its conference call on June 26, 2024 at 2:30 p.m. Mountain time.",
        )
        _, notice = parse(record)
        self.assertEqual(notice["release_session"], "unknown")
        self.assertEqual(notice["scheduled_release_time_et"], "")
        self.assertEqual(notice["call_time_et"], "16:30")
        nvda = wire(
            "NVDA", "NVIDIA", "NVIDIA Sets Conference Call for First-Quarter Financial Results",
            "NVIDIA will host a conference call on May 22, 2024.",
        )
        self.assertIsNone(parse(nvda))

    def test_matching_date_and_approximate_clock(self):
        record = wire(
            "UPS", "UPS", "UPS To Release First-Quarter 2024 Results On Tuesday, April 23, 2024",
            "UPS will announce quarterly results on April 23, 2024, at approximately 6:00 a.m. Eastern Time.",
        )
        _, notice = parse(record)
        self.assertTrue(notice["approximate_clock"])
        self.assertEqual(notice["scheduled_release_time_et"], "06:00")
        record["description"] = record["description"].replace("April 23", "April 24")
        self.assertIsNone(parse(record))

    def test_actual_wire_only_and_reject_ambiguous_issuer(self):
        record = wire("AMD", "Advanced Micro Devices, Inc.", "AMD Reports First Quarter 2024 Financial Results")
        kind, actual = parse(record)
        self.assertEqual(kind, "releases")
        self.assertEqual(actual["released_at_utc"], record["published_utc"])
        self.assertEqual(actual["release_session"], "post-market")
        for patch in [
            {"author": "Other issuer"}, {"tickers": ["AMD", "NVDA"]},
            {"title": "AMD Announces Preliminary First Quarter 2024 Financial Results"},
            {"article_url": "https://example.com/news-release"}, {"publisher": {"name": "Market commentary"}},
            {"published_utc": "2026-07-01T17:00:00Z"},
        ]:
            with self.subTest(patch=patch):
                self.assertIsNone(parse({**record, **patch}))


if __name__ == "__main__":
    unittest.main()
