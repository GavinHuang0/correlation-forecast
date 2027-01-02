"""Independent checks of calendar, missing bars, causal lags and SOXX eligibility."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
import pandas as pd

from scripts import extend_core as e
from scripts import extend_core_verify as direct
from scripts.extend_core_calendar import OLD


class Core(unittest.TestCase):
    def test_calendar(self):
        calendar=json.loads(e.CALENDAR.read_bytes())
        recent=json.loads(OLD.read_bytes())
        sessions=calendar["sessions"]
        self.assertEqual(sessions[756:],recent["sessions"])
        self.assertEqual(sum(s["close"]=="13:00" for s in sessions[:756]),8)
        self.assertEqual([s["date"] for s in sessions[755:757]],["2015-12-31","2016-01-04"])
        self.assertEqual(len(e.price.load_official_sessions(e.CALENDAR)),3393)

    def bars(self):
        records=[("2014-11-28","09:30","13:00"),("2014-12-01","09:30","16:00"),
                 ("2014-12-02","09:30","16:00")]
        bounds=e.session_bounds(records)
        dates=bounds.index
        times=pd.DatetimeIndex([d+pd.Timedelta(hours=9,minutes=30+15*j)
                                for d in dates for j in range(14 if d==dates[0] else 26)])
        bars=pd.DataFrame(dict(timestamp_utc=times.tz_localize("America/New_York").tz_convert("UTC"),
                    symbol="test",bar_start_et=times.strftime("%H:%M:%S"),trade_date=times.normalize(),
                    open=50.+np.arange(len(times)),close=50.5+np.arange(len(times))))
        return bars,dates,bounds

    def test_half_day_and_open(self):
        bars,dates,bounds=self.bars()
        rth,full,gaps=e.gridded(bars,dates,bounds)
        self.assertEqual(len(rth),14+26*2)
        self.assertEqual(len(full),27*2)
        self.assertAlmostEqual(gaps.iloc[1],np.log(64./63.5))
        self.assertAlmostEqual(full.log_return.iloc[0],gaps.iloc[1])

    def test_never_make_a_long_interval(self):
        bars,dates,bounds=self.bars()
        short=bars.drop(index=[13,20]).reset_index(drop=True)
        rth,full,gaps=e.gridded(short,dates,bounds)
        self.assertTrue(np.isnan(gaps.iloc[1]))
        self.assertFalse(((full.trade_date==dates[1])&(full.interval_key=="overnight")).any())
        self.assertEqual(len(rth[rth.trade_date==dates[1]]),24)
        with self.assertRaises(ValueError):
            e.gridded(bars.assign(bar_start_et="09:27:00"),dates,bounds)

    def test_dividend_ratio(self):
        rows=[{"date":"2015-12-31","close":120,"adjclose":90},
              {"date":"2016-01-04","close":100,"adjclose":77}]
        with TemporaryDirectory() as folder:
            temp=Path(folder)/"test.json"
            temp.write_text(json.dumps(dict(rows=rows)))
            self.assertAlmostEqual(e.adjustment(temp),np.log(.77/.75))

    def test_strict_cutoff_on_500_session_window(self):
        rng=np.random.default_rng(217)
        a,b=rng.normal(size=(2,502,27))*.004
        x=direct.history(a,b,np.full(len(a),26),[500])
        a[500:]=99
        b[500:]=-99
        pd.testing.assert_frame_equal(x,direct.history(a,b,np.full(len(a),26),[500]))
        a[:11]=np.nan
        y=direct.history(a,b,np.full(len(a),26),[500]).iloc[0]
        self.assertTrue(pd.isna(y.exp_rc_q))
        self.assertAlmostEqual(x.rc_d.iat[0],y.rc_d)

    def test_separate_support(self):
        cols=set(e.ETF+e.LOO)
        d=pd.DataFrame({k:np.ones(5) for k in cols})
        d["id"]=np.arange(len(d))
        d["benchmark"]=["SOXX","SOXX","SOXX","XLF","SOXX"]
        d[e.DATE]=pd.to_datetime(["2015-01-02"]*4+["2018-01-02"])
        d.loc[[1,2,3,4],"etf_exp_rc_d"]=np.nan
        d.loc[2,"sector_exp_rc_d"]=np.nan
        regular,extra=e.split(d)
        self.assertEqual(regular.id.tolist(),[0])
        self.assertEqual(extra.id.tolist(),[1])

    def test_eligibility_reconciliation(self):
        dates=pd.bdate_range(end=e.START-pd.Timedelta(days=1),periods=502)
        cols=set(e.ETF+e.LOO)
        for s in e.SPECS:
            cols.update((s.response_column,s.persistence_column))
        d=pd.DataFrame({k:np.ones(6) for k in cols})
        d[e.DATE]=dates[-1]
        d["sector"]="Semiconductors"
        d["benchmark"]="SOXX"
        d.loc[0,"target_loo_t1_fisher_z"]=np.nan
        d.loc[[0,1],"loo_rth_rc_d"]=np.nan
        d.loc[2,"sector_exp_rc_m"]=np.nan
        d.loc[3,"etf_exp_rc_m"]=np.nan
        record=next(v for v in e.support(d,dates) if v["target"]=="t1_loo")
        self.assertEqual(record["extra_peer"],1)
        self.assertEqual(record["main"],2)
        self.assertEqual(sum(v for k,v in record.items() if k.startswith("missing_")),4)

    def test_missing_fund_has_local_effect_only(self):
        dates=pd.bdate_range("2014-01-02",periods=30)
        times=["09:30:00","09:45:00","10:00:00"]
        keys={d:frozenset(times) for d in dates}
        sector=e.price.Sector("Semiconductors","SOXX",tuple("ABCDEF"))
        rng=np.random.default_rng(24)
        prices={s:pd.DataFrame(dict(trade_date=dates.repeat(3),interval_key=times*30,
                                    log_return=rng.normal(0,.01,90))) for s in [*sector.stocks,"SOXX"]}
        prices["SOXX"]=prices["SOXX"].drop(index=[31])
        def labels():
            parts=e.target.build_common_rth_components(prices,sector,"A",keys)
            return [e.target.target_and_lag_frame(x,dates.copy(),prefix=k)
                    for k,x in zip(("etf","loo"),parts)]
        before=labels()
        prices["A"].loc[60:,"log_return"]*=2.
        after=labels()
        for k,x,y in zip(("etf","loo"),before,after):
            z=x[f"target_{k}_t1_correlation"]
            self.assertEqual(z.isna().sum(),1)
            self.assertTrue(z.isna()[10])
            self.assertEqual(np.flatnonzero(x[f"target_{k}_t2_correlation"].isna()).tolist(),
                             [6,7,8,9,10,26,27,28,29])
            for tag in ("d","w","m"):
                lag=f"{k}_rth_rc_{tag}"
                np.testing.assert_allclose(x[lag][:21],y[lag][:21],equal_nan=True)


if __name__=="__main__":
    unittest.main()
