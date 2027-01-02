"""Timing, sparse-release and archive checks for the macro jump experiment."""
import unittest

import pandas as pd

from scripts import jump_calendar as study


def events(*rows):
    data = pd.DataFrame(rows, columns=["kind", "release_date", "release_time_et"])
    data["source"] = data.kind.map({"fed": "Federal Reserve", "bea": "BEA"}).fillna("BLS")
    data["release_et"] = pd.to_datetime(
        data.release_date + " " + data.release_time_et
    ).dt.tz_localize(study.ET)
    data["release_date"] = pd.to_datetime(data.release_date)
    return data


class CalendarTests(unittest.TestCase):
    def setUp(self):
        # New York daylight saving time begins between the second and third sessions.
        self.days = pd.bdate_range("2024-03-07", periods=8)

    def test_strict_clock_and_delay(self):
        releases = events(("jobs", "2024-03-08", "08:30"), ("ppi", "2024-03-08", "08:45"),
                          ("other", "2024-03-08", "10:00"), ("fed", "2024-03-08", "14:00"))
        x, ledger = study.build(releases, self.days)
        self.assertEqual(ledger.first_origin.tolist(), list(self.days[[1, 2, 2, 2]]))
        self.assertEqual(ledger.lag_origin.tolist(), [self.days[2]] * 4)
        self.assertEqual(x.loc[1, ["cal_jobs", "cal_ppi", "cal_other", "cal_fed_prev"]].tolist(),
                         [1, 0, 0, 0])
        self.assertEqual(x.loc[1, ["sched_fed", "sched_late", "lag_major"]].tolist(), [1, 1, 0])
        self.assertEqual(x.loc[2, ["cal_ppi", "cal_other", "cal_fed_prev", "release_bls_today"]].tolist(),
                         [1, 1, 1, 0])
        self.assertEqual(x.cal_recent.tolist(), [0, 0, 1, 2, 2, 1, 0, 0])

    def test_holiday_and_right_censoring(self):
        days = self.days.delete(1)
        x, ledger = study.build(events(("jobs", "2024-03-08", "08:30"),
                                       ("fed", "2024-03-18", "14:00")), days)
        self.assertEqual(x.cal_jobs.tolist(), [0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(x.release_major_today.sum(), 0)
        self.assertEqual(x.sched_major_next4.tolist(), [1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(x.sched_fed_next4.tolist(), [0, 0, 1, 1, 1, 1, 0])
        self.assertEqual(x.sched_complete5.tolist(), [1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(x.cal_fed_prev.sum(), 0)
        self.assertTrue(pd.isna(ledger.first_origin.iloc[-1]))

    def test_future_and_excluded_events_are_isolated(self):
        first = ("other", "2024-03-07", "08:30")
        x, _ = study.build(events(first), self.days)
        y, _ = study.build(events(first, ("bea", "2024-03-07", "08:30"),
                                  ("fed", "2024-03-08", "14:00"),
                                  ("cpi", "2024-03-11", "08:30")), self.days)
        strict = [c for c in x if not c.startswith("sched_")]
        pd.testing.assert_frame_equal(x.loc[:1, strict], y.loc[:1, strict])
        self.assertEqual(y.loc[0, "sched_major_next4"], 1)
        self.assertEqual(y.loc[1, "sched_fed"], 1)

    def test_payrolls_are_distinct_from_annual_surveys(self):
        rows = pd.DataFrame({
            "source": ["BLS", "BLS", "Federal Reserve", "Federal Reserve"],
            "release_date": self.days[:4],
            "event_name": ["Employment Situation for February 2024",
                           "Employment Situation of Veterans for Annual 2023", "Fed", "Fed"],
        })
        self.assertEqual(study.classify(rows, self.days[2:3]).tolist(),
                         ["jobs", "other", "fed", "nondecision"])

    @unittest.skipUnless(study.MANIFEST.exists() and study.cal.CAL.exists(), "Requires local archives")
    def test_historical_exceptions_and_coverage(self):
        archive, _ = study.archived()
        daily, ledger = study.build(archive, study.cal.sessions())
        monthly = study.monthly_coverage(ledger[ledger.release_date.ge(study.FIRST)])
        self.assertEqual(len(monthly), 44)
        self.assertTrue(monthly.set_index("reference_month").loc[pd.Period("2025-10")].isna().all())
        x = daily.set_index("forecast_date").loc[study.FIRST:study.LAST]
        self.assertEqual(len(x), 917)
        self.assertEqual(x[["cal_cpi", "cal_jobs", "cal_ppi", "cal_fed_prev"]].sum().tolist(),
                         [43, 43, 43, 30])
        self.assertEqual(x.loc["2025-08-22", "sched_fed"], 0)
        self.assertEqual(x.loc["2025-08-25", "cal_fed_prev"], 0)
        self.assertEqual(x.loc["2025-10-01":"2025-12-31"].query("cal_major == 1")
                         .index.strftime("%Y-%m-%d").tolist(),
                         ["2025-10-24", "2025-11-20", "2025-11-25", "2025-12-16", "2025-12-18"])
        self.assertEqual(x.loc["2026-01", "cal_ppi"].sum(), 2)
        self.assertEqual(x.loc["2026-02-11", "cal_jobs"], 1)
        self.assertEqual(x.loc["2026-02-13", "cal_cpi"], 1)
        shifted = x.index[(x.cal_major == 1) & (x.release_major_today == 0)]
        self.assertEqual(shifted.strftime("%Y-%m-%d").tolist(), ["2023-04-10", "2026-04-06"])


if __name__ == "__main__":
    unittest.main()
