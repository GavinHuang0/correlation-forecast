"""Regression tests for the new-stock construction in Experiment 1B.1."""
import json
import unittest
import numpy as np
import pandas as pd

from scripts import expansion_core as ec


class ExpansionCoreTests(unittest.TestCase):
    @unittest.skipUnless(ec.OUTPUT.exists(), "Requires assembled expansion archive")
    def test_raw_bars_reproduce_400_correlations(self):
        """Independent price-to-forecast checks on a stress day and an early close."""
        panel = pd.read_parquet(ec.OUTPUT).set_index(["stock", "forecast_date"])
        config = json.loads(ec.CONFIG.read_bytes())
        exchange = json.loads(ec.CALENDAR.read_bytes())["sessions"]
        schedule = {pd.Timestamp(d["date"]):(d["open"],d["close"]) for d in exchange}
        days = pd.DatetimeIndex(schedule.keys())
        dates = pd.to_datetime(["2025-04-07","2025-07-03"])
        origins = days.get_indexer(dates)
        required = {day for i in origins for day in days[i-21:i+5]}
        comparisons = 0
        for group in config["sectors"]:
            raw = {}
            etf = group["benchmark"]
            for symbol in [etf,*group["stocks"],*group["add"]]:
                directory = ec.NEW_BARS if symbol in group["add"] else ec.price.DEFAULT_REGULAR_DIR
                bars = pd.read_csv(directory/symbol/"2025.csv.gz", parse_dates=["trade_date"],
                                   usecols=["trade_date","bar_start_et","open","close"])
                for day,x in bars.loc[bars.trade_date.isin(required)].groupby("trade_date"):
                    start,end = schedule[day]
                    grid = pd.date_range(f"{day.date()} {start}", f"{day.date()} {end}",
                                         inclusive="left", freq="15min")
                    self.assertEqual(x.bar_start_et.tolist(), grid.strftime("%H:%M:%S").tolist())
                    p = np.r_[x.open.iloc[0],x.close.to_numpy()]
                    raw[symbol,day] = p[1:]/p[:-1]-1
            for j,stock in enumerate(group["add"]):
                peers = [s for k,s in enumerate(group["stocks"]) if k != [0,1,3,4][j]]
                for day,i in zip(dates,origins,strict=True):
                    expected = panel.loc[(stock,day)]
                    periods = {"t1":days[i:i+1], "t2":days[i:i+5],
                               **{f"r{k}":days[i-k:i] for k in (1,5,21)}}
                    for label,dates_in_window in periods.items():
                        x = np.log1p(np.concatenate([raw[stock,d] for d in dates_in_window]))
                        for b in ("etf","loo"):
                            y = np.log1p(np.concatenate([raw[etf,d] if b == "etf" else
                                np.mean([raw[p,d] for p in peers],axis=0) for d in dates_in_window]))
                            actual = x@y/(np.linalg.norm(x)*np.linalg.norm(y))
                            key = f"target_{b}_{label}_correlation" if label[0] == "t" else f"{b}_{label}"
                            self.assertAlmostEqual(actual,expected[key],delta=1e-10,
                                                   msg=f"{stock} {day.date()} {key}")
                            comparisons += 1
        self.assertEqual(comparisons, 400)

    def test_fixed_five_basket(self):
        group = dict(stocks=list("ABCDEF"), add=list("GHIJ"))
        result = ec.baskets(group, [0,1,3,4])
        self.assertEqual(result["G"], tuple("BCDEF"))
        self.assertEqual(result["I"], tuple("ABCEF"))
        for peers in result.values():
            self.assertEqual(len(set(peers)), 5)
            self.assertFalse(set(peers).intersection("GHIJ"))
        for bad in [(0,1,2,2), (0,1,2,6), (0,1,2)]:
            with self.assertRaises(ValueError):
                ec.baskets(group, bad)
        with self.assertRaises(ValueError):
            ec.baskets(dict(group, add=list("GHIJ")[:3]+["F"]), [0,1,3,4])

    @staticmethod
    def bars(sessions, symbol, seed=0):
        stamps = pd.DatetimeIndex([s + pd.Timedelta(hours=9, minutes=30+15*k)
                                   for s in sessions for k in range(26)])
        rng = np.random.default_rng(seed)
        values = 100*np.exp(rng.normal(0,.002,2*len(stamps)).cumsum())
        return pd.DataFrame(dict(symbol=symbol, timestamp_utc=stamps.tz_localize(
            "America/New_York").tz_convert("UTC"), trade_date=stamps.normalize(),
            bar_start_et=stamps.strftime("%H:%M:%S"), open=values[::2], close=values[1::2]))

    def test_interval_parity_with_holes_and_absent_day(self):
        sessions = pd.bdate_range("2024-03-07", periods=6)
        bars = self.bars(sessions, "A")
        bars = bars.loc[~bars.trade_date.eq(sessions[3])].drop([12,26,50]).reset_index(drop=True)
        for overnight, parsed in enumerate(ec.intervals(bars, sessions)):
            direct = ec.price.build_interval_returns(bars, include_overnight=bool(overnight),
                                                     official_sessions=sessions)
            pd.testing.assert_frame_equal(parsed, direct, check_exact=True)

    def test_labels_consume_future_sessions_but_features_do_not(self):
        sessions = pd.bdate_range("2024-02-01", periods=33)
        records = [(s.strftime("%Y-%m-%d"), "09:30", "16:00") for s in sessions]
        expected = [ec.price.expected_interval_keys(records, include_overnight=o) for o in (False,True)]
        bars = {s:self.bars(sessions,s,i) for i,s in enumerate("ABCDEFG")}

        def panel():
            rth = {stock:ec.intervals(b, sessions)[0] for stock,b in bars.items()}
            raw = ec.target.build_common_rth_components(rth, ec.price.Sector(
                "test", "G", tuple("ABCDEF")), "A", expected[0])
            return [ec.target.target_and_lag_frame(components,sessions.copy(),prefix=p)
                    for components,p in zip(raw, ("etf","loo"))]
        before = panel()
        changed = sessions[25]
        bars["A"].loc[bars["A"].trade_date.eq(changed), "close"] *= 1.2
        after = panel()
        for i,p in enumerate(("etf","loo")):
            lags = [f"{p}_rth_rc_{l}" for l in ("d","w","m")]
            pd.testing.assert_frame_equal(before[i].loc[:25,lags],after[i].loc[:25,lags])
            for h,start in (("t1",25),("t2",21)):
                field = f"target_{p}_{h}_correlation"
                np.testing.assert_allclose(before[i][field][:start], after[i][field][:start], atol=1e-12)
                self.assertNotAlmostEqual(before[i][field].iloc[start],after[i][field].iloc[start])
        # A single missing peer bar excludes both targets and all windows touching it.
        bars["D"] = bars["D"].drop(25*26+12).reset_index(drop=True)
        missing = panel()
        for i,p in enumerate(("etf","loo")):
            self.assertTrue(pd.isna(missing[i].loc[25,f"target_{p}_t1_correlation"]))
            self.assertTrue(missing[i].loc[21:25,f"target_{p}_t2_correlation"].isna().all())
            self.assertTrue(pd.notna(missing[i].loc[26,f"target_{p}_t2_correlation"]))


if __name__ == "__main__":
    unittest.main()
