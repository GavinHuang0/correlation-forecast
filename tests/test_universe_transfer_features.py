import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import universe_transfer_features as features


class TransferFeatureTests(unittest.TestCase):
    def test_snapshot_rejects_missing_or_duplicate_year_before_reading_outcomes(self):
        sessions = pd.DatetimeIndex(["2024-09-23", "2025-07-10", "2026-01-02"])
        files = [Path(f"{year}.csv.gz") for year in range(2024, 2027)]

        def manifest(path):
            year = path.name[:4]
            return json.dumps({
                "request": {"timeframe": "15Min", "regular_session_only": False,
                            "feed": "sip", "adjustment": "all"},
                "market_calendar": {"sha256": "digest"}, "symbol": "S",
                "chunk": {"start": year + "-01-01", "end": year + "-12-31"},
            }).encode()

        with patch.object(features.context, "completed_csv_paths") as paths, \
                patch.object(Path, "read_bytes", manifest):
            paths.return_value = files
            self.assertEqual(features._snapshot(Path("."), {"S"}, "digest", sessions), {"S": files})
            for bad in ([files[0], files[2]], files + [files[1]]):
                paths.return_value = bad
                with self.assertRaisesRegex(ValueError, "chunks for S on 2025"):
                    features._snapshot(Path("."), {"S"}, "digest", sessions)

    def test_session_partition_honors_cutoff_and_early_close(self):
        records = (("2024-07-03", "09:30", "13:00"), ("2024-07-05", "09:30", "16:00"))
        hours = ["03:45", "04:00", "08:45", "09:00", "09:15", "09:30",
                 "12:45", "13:00", "15:45", "16:00", "19:45", "20:00"]
        dates = pd.DatetimeIndex([f"{day} {time}" for day, _, _ in records for time in hours])
        bars = pd.DataFrame({
            "trade_date": dates.normalize(), "bar_start_et": dates.strftime("%H:%M:%S"),
            "timestamp_utc": dates.tz_localize("America/New_York").tz_convert("UTC"), "symbol": "S",
        })
        regular, pre, post = features.split_bars(bars, records)
        self.assertEqual(list(pre.bar_start_et), ["04:00:00", "08:45:00"] * 2)
        self.assertEqual(list(regular.index), [5, 6, 17, 18, 19, 20])
        self.assertEqual(list(post.index), [7, 8, 9, 10, 21, 22])
        bars.loc[0, "bar_start_et"] = "04:00:00"
        with self.assertRaisesRegex(ValueError, "timestamp"):
            features.split_bars(bars, records)

    def test_final_four_sessions_are_exit_only(self):
        dates = pd.bdate_range("2020-01-02", periods=530)
        actual = features._entry_dates(dates, dates[-20], dates[-1])
        self.assertTrue(dates[-20:-4].equals(actual))
        with self.assertRaisesRegex(ValueError, "history"):
            features._entry_dates(dates, dates[500], dates[-1])
        with self.assertRaisesRegex(ValueError, "five"):
            features._entry_dates(dates, dates[-4], dates[-1])

    def _inputs(self):
        sector = features.core.Sector("industry", "ETF", tuple(f"A{i}" for i in range(10)))
        sessions = pd.bdate_range("2024-01-03", periods=260)
        rng = np.random.default_rng(2610)
        returns, prices = {}, []
        for symbol in [*sector.stocks, sector.benchmark]:
            changes = rng.normal(0, .006, size=(len(sessions), 2))
            returns[symbol] = pd.DataFrame({
                "trade_date": sessions.repeat(2), "interval_key": ["09:30:00", "09:45:00"] * len(sessions),
                "log_return": changes.reshape(-1),
            })
            prices.append(pd.DataFrame({
                "trade_date": sessions, "symbol": symbol, "open": 100.,
                "close": 100. * np.exp(changes.sum(axis=1)),
            }))
        return returns, pd.concat(prices, ignore_index=True), sector, sessions

    def test_ten_name_weekly_moments_are_shifted_before_forecasting(self):
        intervals, prices, sector, sessions = self._inputs()
        protocol = features.spread.load_protocol(features.PROTOCOL)
        frame = features._lagged_inputs(intervals, prices, sector, sessions, protocol)
        self.assertEqual(len(frame), len(sessions) * 10)
        row = frame[(frame.stock == "A0") & (frame.forecast_date == sessions[-1])].iloc[0]
        x = intervals["A0"].log_return.to_numpy()[-12:-2]
        y = intervals["ETF"].log_return.to_numpy()[-12:-2]
        self.assertAlmostEqual(row.persistence_correlation, x @ y / np.sqrt((x @ x) * (y @ y)))
        self.assertAlmostEqual(row.history_etf_stock_rth_log_return_lag1, x[-2:].sum())
        self.assertAlmostEqual(row.history_etf_benchmark_rth_log_return_lag1, y[-2:].sum())
        self.assertAlmostEqual(row.return_divergence, row.rolling_beta * y.sum() - x.sum())
        # Even a large shock on the forecast date cannot change its own predictors.
        intervals["A0"].loc[lambda f: f.trade_date.eq(sessions[-1]), "log_return"] += .10
        prices.loc[(prices.symbol == "A0") & (prices.trade_date == sessions[-1]), "close"] *= np.exp(.20)
        perturbed = features._lagged_inputs(intervals, prices, sector, sessions, protocol)
        pd.testing.assert_frame_equal(frame, perturbed)

    def test_missing_peer_affects_history_without_removing_future_entries(self):
        intervals, prices, sector, sessions = self._inputs()
        prices = prices[~((prices.symbol == "A9") & (prices.trade_date == sessions[-2]))]
        frame = features._lagged_inputs(intervals, prices, sector, sessions,
                                        features.spread.load_protocol(features.PROTOCOL))
        actual = frame[frame.forecast_date.eq(sessions[-1])]
        self.assertEqual(len(actual), 10)
        self.assertTrue(actual.persistence_correlation.isna().all())
        self.assertTrue(actual.history_etf_stock_rth_log_return_lag1.isna().all())
        self.assertEqual(actual.return_divergence.notna().sum(), 9)
        self.assertTrue(frame.loc[frame.forecast_date.eq(sessions[-2]), "persistence_correlation"]
                        .notna().all())


if __name__ == "__main__":
    unittest.main()
