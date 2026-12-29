"""Calendar and adjusted endpoint checks without any downloaded bars."""

import unittest

import numpy as np
import pandas as pd

from scripts.continuous_spread_prices import check_against_v1, official_bars, session_prices


class ContinuousSpreadPriceTests(unittest.TestCase):
    def setUp(self):
        self.schedule = official_bars((
            ("2024-01-02", "09:30", "16:00"),
            ("2024-07-03", "09:30", "13:00"),
        ))
        self.bars = self.schedule.assign(
            symbol="S", open=np.arange(100., 140.), close=np.arange(101., 141.)
        )

    def test_early_close_dst_and_unsorted_bars(self):
        self.assertEqual(len(self.bars), 26 + 14)
        self.assertEqual(self.bars.timestamp_utc.iloc[0].hour, 14)
        self.assertEqual(self.bars.timestamp_utc.iloc[26].hour, 13)
        self.assertEqual(self.bars.bar_start_et.iloc[-1], "12:45:00")
        result = session_prices(self.bars.iloc[::-1], self.schedule)
        self.assertEqual(list(result.columns), ["trade_date", "symbol", "open", "close"])
        self.assertEqual(result.open.tolist(), [100., 126.])
        self.assertEqual(result.close.tolist(), [126., 140.])

    def test_missing_open_middle_or_close_excludes_session(self):
        for row in (0, 10, 25):
            with self.subTest(row=row):
                result = session_prices(self.bars.drop(index=row), self.schedule)
                self.assertEqual(result.trade_date.tolist(), [pd.Timestamp("2024-07-03")])

    def test_inconsistent_metadata_rejected(self):
        for key, value in (
            ("trade_date", pd.Timestamp("2024-01-03")),
            ("bar_start_et", "09:45:00"),
            ("timestamp_utc", pd.Timestamp("2024-01-02T14:31Z")),
            ("open", 0.), ("close", np.nan), ("symbol", "T"),
        ):
            with self.subTest(key=key):
                bad = self.bars.copy()
                bad.loc[0, key] = value
                with self.assertRaises(ValueError):
                    session_prices(bad, self.schedule)
        with self.assertRaisesRegex(ValueError, "unique"):
            session_prices(pd.concat([self.bars, self.bars.iloc[[0]]]), self.schedule)

    def test_v1_requires_both_keys_and_matching_returns(self):
        result = session_prices(self.bars, self.schedule)
        reference = result[["trade_date", "symbol"]].assign(
            rth_simple_return=[.26, 14 / 126]
        )
        self.assertLess(check_against_v1(result, reference), 1e-12)
        with self.assertRaisesRegex(ValueError, "coverage"):
            check_against_v1(result, reference.iloc[:-1])
        with self.assertRaisesRegex(ValueError, "returns"):
            check_against_v1(result, reference.assign(rth_simple_return=.26))


if __name__ == "__main__":
    unittest.main()
