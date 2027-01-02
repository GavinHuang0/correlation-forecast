"""Ex-post earnings masks have distinct boundaries and use complete exchange dates."""
import unittest
from unittest.mock import patch

import pandas as pd

from scripts import protected_actual as actual


class ActualTimingTests(unittest.TestCase):
    def setUp(self):
        # January 15 is a market holiday. Friday's after-close report reacts on Tuesday.
        self.s = pd.bdate_range("2024-01-02", periods=22).difference([pd.Timestamp("2024-01-15")])
        self.events = pd.DataFrame(dict(
            stock=list("ABCDEF"),
            reported_date=self.s[[8, 9, 14, 15, 16, 17]],
            session=["post-market"] + 5 * ["pre-market"],
            reaction_date=self.s[[9, 9, 14, 15, 16, 17]]))

    def data(self, starts, h):
        return pd.DataFrame([dict(stock=ticker, sector="tech", forecast_date=self.s[i],
                                  end_date=self.s[i+h-1], target="t1_etf" if h == 1 else "t2_loo")
                             for i in starts for ticker in "ABCDEF"])

    def test_session_reconciliation(self):
        self.assertEqual(str(self.s[8].date()), "2024-01-12")
        self.assertEqual(str(self.s[9].date()), "2024-01-16")
        actual._validate_events(self.events, self.s)
        self.events.loc[0, "reaction_date"] = self.s[8]
        with self.assertRaisesRegex(ValueError, "disagrees"):
            actual._validate_events(self.events, self.s)
        self.events.loc[0, "session"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unknown"):
            actual._validate_events(self.events, self.s)

    def test_origins_preserved_and_post_clock_survives_omissions(self):
        p = self.data([8, 10, 11, 12], 1).iloc[::-1]
        with patch.object(actual, "_archive", return_value=(self.events, self.s)):
            result = actual.add_actual(p)
        pd.testing.assert_frame_equal(result[p.columns], p)
        a = result.loc[result.stock.eq("A")].sort_values("forecast_date")
        self.assertEqual(list(a.actual_post), [False, True, True, False])
        self.assertEqual(list(a.actual_day1), [False, True, False, False])
        self.assertEqual(list(a.actual_day2), [False, False, True, False])
        self.assertFalse(a.actual_event.any())

    def test_peer_omits_self_and_includes_simultaneous_reports(self):
        p = self.data([9, 14], 1)
        x = actual._masks(p, self.events, self.s, 1)
        self.assertTrue(x.loc[:5, "actual_peer"].all())
        self.assertTrue(x.loc[8, "actual_event"])
        self.assertFalse(x.loc[8, "actual_peer"])
        self.assertTrue(x.loc[7, "actual_peer"])

    def test_five_session_edges(self):
        p = self.data([4, 5, 9, 10, 11], 5)
        x = actual._masks(p, self.events, self.s, 5).loc[p.stock.eq("A")]
        self.assertEqual(list(x.actual_event), [False, True, True, False, False])
        self.assertEqual(list(x.actual_post), [False, False, False, True, False])
        self.assertTrue(x.actual_day2.iloc[-1])

    def test_invalid_coverage_rejected(self):
        p = self.data([9], 1)
        with self.assertRaisesRegex(ValueError, "six-company"):
            actual._masks(p.iloc[:-1], self.events, self.s, 1)
        with self.assertRaisesRegex(ValueError, "issuer"):
            actual._masks(p, self.events.iloc[:-1], self.s, 1)
        with self.assertRaisesRegex(ValueError, "horizon"):
            actual._masks(p, self.events, self.s, 5)
        p["end_date"] = pd.Timestamp("2026-07-01")
        with self.assertRaisesRegex(ValueError, "evaluation panel"):
            actual.add_actual(p)


if __name__ == "__main__":
    unittest.main()
