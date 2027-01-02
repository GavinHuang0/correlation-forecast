import unittest

import pandas as pd

from scripts import news5g_filters as filters


def story(key, time, headline, body=""):
    return dict(extract_id=key, article_id=key, publication=pd.Timestamp(time, tz="America/New_York"),
                headline=headline, description=body,
                cutoff=pd.Timestamp("2025-06-09 09:00", tz="America/New_York"))


class NewsScreens(unittest.TestCase):
    def test_normalized_title_inclusive_72_hours(self):
        rows = pd.DataFrame([
            story("a", "2025-06-06 08:01", "Battery launch!", "zebra"),
            story("b", "2025-06-09 08:01", "BATTERY, launch", "charge"),
            story("c", "2025-06-06 08:00", "Oil delivery"),
            story("d", "2025-06-09 08:00:01", "Oil delivery"),
        ])
        d = filters.near_duplicates(rows).set_index("extract_id")
        self.assertTrue(d.loc["b", "same_title"])
        self.assertFalse(d.loc[["a", "c", "d"], "removed"].any())

    def test_later_stories_cannot_change_a_decision(self):
        rows = pd.DataFrame([
            story("b", "2025-06-09 06:00", "Airline tender"),
            story("a", "2025-06-09 06:00", "Airline tender"),
            story("c", "2025-06-09 07:00", "Motor orders"),
            story("d", "2025-06-09 08:30", "Motor orders"),
        ])
        prefix = filters.near_duplicates(rows.iloc[:3])
        result = filters.near_duplicates(rows.iloc[::-1])
        pd.testing.assert_frame_equal(prefix, result.iloc[:3])
        self.assertEqual(result.loc[result.removed, "extract_id"].tolist(), ["b", "d"])

    def test_cosine_matches_when_headlines_differ(self):
        body = "delivery ramp shipment volume order recovery expanded revenue operating margin " * 6
        rows = pd.DataFrame([story("a", "2025-06-09 01:01", "Truck demand", body),
                             story("b", "2025-06-09 01:02", "Fleet update", body)])
        d = filters.near_duplicates(rows)
        self.assertTrue(d.removed.iloc[1])
        self.assertGreaterEqual(d.max_cosine.iloc[1], filters.THRESHOLD)
        self.assertFalse(d.same_title.any())

    def test_excluded_article_never_enters_comparison_history(self):
        rows = pd.DataFrame([story("training", "2025-06-09 07:00", "Solar power request"),
                             story("new", "2025-06-09 07:58", "Solar power request")])
        d, screens = filters.screens(rows, ["training"])
        self.assertEqual(len(d), 1)
        for frame in screens.values():
            self.assertEqual(frame.extract_id.tolist(), ["new"])

    def test_cutoffs_are_strict_and_independent(self):
        rows = pd.DataFrame([
            story("a", "2025-06-09 07:59:59", "Oil stocks"),
            story("b", "2025-06-09 08:00:00", "Oil stocks"),
            story("c", "2025-06-09 08:44:59", "Bond yields"),
            story("d", "2025-06-09 08:45:00", "Employment figures"),
        ])
        _, screens = filters.screens(rows, [])
        self.assertEqual(screens["base"].article_id.tolist(), ["a", "b", "c", "d"])
        self.assertEqual(screens["before0800"].article_id.tolist(), ["a"])
        self.assertEqual(screens["before0845"].article_id.tolist(), ["a", "b", "c"])
        self.assertEqual(screens["near72"].article_id.tolist(), ["a", "c", "d"])

    def test_same_excerpt_copies_share_a_decision(self):
        rows = pd.DataFrame([
            story("a", "2025-06-09 05:01", "Device forecast"),
            story("b", "2025-06-09 06:01", "Device forecast"),
            story("c", "2025-06-09 07:01", "Device forecast"),
        ])
        rows.loc[2, "extract_id"] = "b"
        decisions, screens = filters.screens(rows, [])
        self.assertEqual(len(decisions), 2)
        self.assertEqual(screens["near72"].article_id.tolist(), ["a"])


if __name__ == "__main__":
    unittest.main()
