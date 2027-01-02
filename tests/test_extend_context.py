"""Synthetic checks for the historical context extension and feed seam."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import extend_context as e


class ContextExtension(unittest.TestCase):
    def test_historical_feature_contract(self):
        self.assertEqual(len(e.FEATURES),34)
        frame=pd.DataFrame({k:[0] for k in e.EXTENDED if k.endswith("_available")})
        q=e.missing_extended(frame)
        self.assertTrue(q[[k for k in e.EXTENDED if not k.endswith("_available")]].isna().all().all())
        q["premarket_volume"]=200.
        with self.assertRaises(ValueError):
            e.missing_extended(q)

    def test_missingness_is_part_of_control(self):
        d=pd.DataFrame([dict(forecast_date=pd.Timestamp("2017-12-29"),stock="AAA",sector="x",
                             **{name:1. for name in e.FEATURES})])
        d2=d.copy()
        d2["vix_lag1"]=np.nan
        with self.assertRaises(AssertionError):
            e.compare(d,d2)

    def test_seam(self):
        dates=pd.to_datetime(["2015-12-28","2015-12-29","2015-12-30","2015-12-31","2016-01-04",
                              "2016-01-05","2016-01-06","2016-01-07"])
        def rows(days,value):
            d=pd.DataFrame([dict(forecast_date=dt,stock=f"S{k}",sector="A") for dt in days for k in range(30)])
            for name in e.REG:
                d[name]=value
            return d
        with tempfile.TemporaryDirectory() as tmp:
            left=Path(tmp)/"left"
            right=Path(tmp)/"right"
            for folder,block in [(left,dates[:4]),(right,dates[4:])]:
                folder.mkdir()
                obs=pd.DataFrame([dict(date=d,series_id=s,value=10.+dates.get_loc(d)**2)
                                  for d in block for s in ("DGS2","DGS5","DGS10","VIXCLS")])
                obs.to_csv(folder/"fred_market_series.csv",index=False)
            early=e.quant.attach_market_context(rows(dates[:5],1.),left)
            late=e.quant.attach_market_context(rows(dates[4:],np.nan),right)
            with patch.object(e.source,"OUT",left),patch.object(e.quant,"DEFAULT_OFFICIAL_DIR",right):
                result,updates=e.bridge(early,late)
                self.assertEqual(len(result),240)
                self.assertEqual(updates["vix_lag1"],30)
                self.assertEqual(updates["treasury_2y_change_lag2"],90)
                first=result[result.forecast_date==dates[4]]
                self.assertTrue(first[e.REG].eq(1.).all().all())
                self.assertTrue(first.vix_lag1.eq(19.).all())
                self.assertTrue(first.treasury_5y_lag2.eq(14.).all())
                self.assertTrue(first.treasury_10y_change_lag2.eq(3.).all())
                self.assertTrue(result[result.forecast_date==dates[5]][e.REG].isna().all().all())
                late.loc[late.forecast_date==dates[4],e.REG]=1.
                with self.assertRaises(ValueError):
                    e.bridge(early,late)


if __name__=="__main__":
    unittest.main()
