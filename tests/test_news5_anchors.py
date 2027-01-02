"""Checks on the hand-reviewed release reference, independent of the local text cache."""
import unittest
import pandas as pd

from scripts.news5_anchors import check_clock, compare, REVIEW, VALUES


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.ledger = pd.DataFrame([dict(indicator="nfp", period="2026-02", unit="thousands",
            release_time_et="08:30", release_date="2026-03-06", actual=-92, consensus_date="2026-03-02",
            consensus=60, release_id="a")]).set_index("indicator")

    def test_cutoffs(self):
        day = "2026-03-06"
        def early(t):
            return check_clock(day, day, pd.Timestamp(day + " " + t, tz="UTC"))
        self.assertTrue(early("13:30"))
        self.assertFalse(early("13:45"))
        for t in ("13:29", "14:00"):
            with self.assertRaises(ValueError):
                early(t)
        self.assertTrue(check_clock("2026-04-03", "2026-04-06", pd.Timestamp("2026-04-04", tz="UTC")))

    def test_estimates_and_inferences_are_separate(self):
        actual, forecast, _ = VALUES["54d7830b82"]
        self.assertEqual(compare(actual, self.ledger)["check"], "first_print_match")
        self.assertEqual(compare(forecast, self.ledger)["check"], "different_estimate")
        for role, expected in [("expectation", "different_estimate"), ("inferred_period", "conditional_match")]:
            self.assertEqual(compare((actual[0], role, *actual[2:]), self.ledger)["check"], expected)

    def test_reject_mislabeled_claim(self):
        for key, value in [("period", "2026-01"), ("unit", "percent"), ("consensus_date", "2026-03-06")]:
            with self.assertRaises(ValueError):
                compare(VALUES["54d7830b82"][0], self.ledger.assign(**{key: value}))

    def test_annual_and_unspecified_rates_excluded(self):
        self.assertEqual({k for k, v in REVIEW.items() if v[0] == "print"}, set(VALUES))
        self.assertEqual(len(REVIEW), 19)
        self.assertEqual(len(VALUES), 4)
