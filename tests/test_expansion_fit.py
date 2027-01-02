"""Checks for the training-only additions, cutoff dates and fixed settings."""
import unittest
from datetime import date, time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import expansion_prices as prices, expansion_fit as fit


class TrainingOnly(unittest.TestCase):
    def test_ten_group_contains_two_complementary_eights(self):
        variants = fit.designs()
        self.assertEqual([len(x) for x in variants.values()],[30,40,40,50])
        self.assertEqual(variants["8a"] & variants["8b"], variants["6"])
        self.assertEqual(variants["8a"] | variants["8b"], variants["10"])

    def test_no_new_sector_dates_and_no_new_test_tickers(self):
        dates = pd.date_range("2020-01-01",periods=18)
        rows = [{"stock":s,"sector":sector,"forecast_date":d, "y":.01,"base":.02,
                 "outcome":d+pd.Timedelta(days=4)}
                for sector in ("oil","bank") for s in ("old","new") for d in dates]
        data = pd.DataFrame(rows)
        missing = (data.stock=="old") & (data.sector=="oil") & (data.forecast_date==dates[1])
        data.loc[missing,"y"] = np.nan
        spec = SimpleNamespace(response_column="y",persistence_column="base",target_end_column="outcome")
        fold = dict(train_start=dates[0],train_end=dates[5],validation_start=dates[6],
                    validation_end=dates[11],test_start=dates[12],test_end=dates[17])
        a,b,c = fit.blocks(data,spec,fold,data.stock.eq("old"))
        self.assertEqual([len(a),len(b),len(c)], [6,8,4])
        self.assertTrue(data.stock[c].eq("old").all())
        self.assertFalse(((data.sector[a]=="oil") & (data.forecast_date[a]==dates[1])).any())
        for x,y in [(a,b),(b,c)]:
            self.assertLess(data.outcome[x].max(),data.forecast_date[y].min())

    def test_fixed_settings_use_only_original_selection(self):
        df = pd.DataFrame({"a":range(20),"y":np.sin(np.arange(20))})
        pred,rule = fit.native.estimate(df[:10],df[10:16],df[16:][["a"]],["a"],"y",False)
        with patch.object(fit.base,"penalty",side_effect=AssertionError("unexpected tuning")):
            frozen = fit.frozen_predict(df[:16],df[16:][["a"]],["a"],"y",False,rule)
        np.testing.assert_allclose(pred,frozen,rtol=0,atol=1e-13)

    def test_ticker_mapping_for_2026_only(self):
        client = prices.Client(prices.api.Credentials("",""),request_pause=0)
        with patch.object(prices.api.AlpacaClient,"get_json",return_value=({},None)) as mock, \
             patch.object(prices.time,"sleep"):
            for symbol,end,asof in [("BK","2026-07-01","2026-05-20"),
                                    ("BK","2026-01-01",None),("USB","2026-07-01",None)]:
                client.get_json({"symbols":symbol,"end":end})
                self.assertEqual(mock.call_args.args[0].get("asof"),asof)

    def test_extended_bounds_on_short_day(self):
        d = date(2023,11,24)
        days = {d: prices.api.MarketSession(time(9,30),time(13))}
        bars = [{"t":f"2023-11-24T{clock}:00Z"}
                for clock in ("09:00","13:45","14:00","17:45","18:00","23:45")]
        rows = prices.separate("TXN",bars,days,prices.api.DateChunk(d,d))
        self.assertEqual([r["session"] for r in rows],["premarket"]*2+["aftermarket"]*2)
        self.assertEqual([r["bar_start_et"] for r in rows],["04:00:00","08:45:00","13:00:00","18:45:00"])
