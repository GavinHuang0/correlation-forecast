"""Read-only cross-checks for the overnight inputs. No forecast labels required."""
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.shock_features import bars, common, DATE, DEST, DOC, EXCHANGE, FIRST, LAST, grid, source
from scripts.forecast_transfer import PATHS, csv


def close_and_scale(paths, days):
    """Derive prior-session marks and scales by daily grouping of the raw regular bars."""
    x = bars.read_bar_files(paths).sort_values(["symbol","timestamp_utc"])
    et = x.timestamp_utc.dt.tz_convert(EXCHANGE).dt.tz_localize(None)
    x["day"] = et.dt.normalize()
    x["time"] = et.dt.hour*60 + et.dt.minute + 15
    groups = x.groupby(["day","symbol"])
    x["square"] = np.log(x.close/groups.close.shift().fillna(x.open))**2
    closes = groups.close.last().unstack()
    std = np.sqrt(groups.square.sum().unstack().rolling(21).mean())
    last = groups.time.last().unstack()
    for date, _, end in grid.price.load_calendar_records(bars.DEFAULT_CALENDAR):
        if date in days:
            h,m=map(int,end.split(":"))
            if not last.loc[date].eq(60*h+m).all():
                raise ValueError(f"Missing closing marks {date}")
    return closes.shift().loc[days],std.shift().loc[days]


def run():
    meta=common.load_json(DOC/"audit.json")
    strict=common.load_json(DOC/"freshaudit.json")
    if strict["digests"]!=meta["digests"]:
        raise ValueError("Different archives for the two timing rules")
    for path,digest in {**meta["files"],**strict["files"]}.items():
        if common.sha256_file(Path(path))!=digest:
            raise ValueError(f"Different input {path}")
    market=pd.read_parquet(DEST/"market.parquet").set_index(DATE)
    stocks=pd.read_parquet(DEST/"stocks.parquet").set_index([DATE,"stock"]).sort_index()
    fresh=pd.read_parquet(DEST/"freshstocks.parquet").set_index([DATE,"stock"]).sort_index()
    mf=pd.read_parquet(DEST/"freshmarket.parquet").set_index(DATE)
    pd.testing.assert_index_equal(stocks.index,fresh.index)
    pd.testing.assert_index_equal(market.index,mf.index)
    days=market.index
    pairs=bars.load_pairs(bars.DEFAULT_CONFIG)
    mapping={p.stock:p.benchmark for p in pairs}
    names=sorted({*mapping,*mapping.values(),"SPY"})
    regular=sorted(p for name in names for p in (bars.DEFAULT_REGULAR_DIR/name).glob("*.csv.gz")
                   if 2022 <= int(p.name[:4]) <= 2026)
    pre=sorted(p for p in (bars.DEFAULT_EXTENDED_DIR/"premarket").glob("*/*.csv.gz")
               if FIRST <= p.name[:10] <= LAST)
    if (source(regular,names,"regular")!=meta["digests"]["regular"] or
            source(pre,names,"premarket")!=meta["digests"]["premarket"]):
        raise ValueError("Inputs changed")
    lag,sigma=close_and_scale(regular,days)
    panel=pd.read_parquet(PATHS.panel,columns=[DATE,"stock","stock_overnight_return","sector_overnight_return"],
                          filters=[(DATE,">=",days.min()),(DATE,"<=",days.max())]).set_index([DATE,"stock"]).sort_index()
    pd.testing.assert_index_equal(panel.index, stocks.index)
    pm=bars.read_bar_files(pre)
    end=pm.timestamp_utc.dt.tz_convert(EXCHANGE).dt.tz_localize(None)+pd.Timedelta(minutes=15)
    pm["day"]=end.dt.normalize()
    pm["end"]=end.dt.hour*60+end.dt.minute
    pm=pm.sort_values("end")
    def mark(t,field="close"):
        return pm.loc[pm.end.le(t)].groupby(["day","symbol"])[field].last().unstack().reindex(days)
    def align(x,fund=False):
        tickers=[mapping[s] if fund else s for s in stocks.index.get_level_values("stock")]
        return x.to_numpy()[days.get_indexer(stocks.index.get_level_values(DATE)),x.columns.get_indexer(tickers)]
    stats=[]
    def verify(feature,a,b):
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-10,equal_nan=True)
        stats.append(dict(feature=feature,entries=len(b),observed=np.isfinite(b).sum(),
                          missing=np.isnan(b).sum(),max_abs_error=np.nanmax(np.abs(np.asarray(a)-np.asarray(b)))))
    # The 09:00 data are read only to confirm alignment with earlier models' archived inputs.
    r9=mark(540)/lag-1
    verify("existing_stock_0900",align(r9),panel.stock_overnight_return)
    verify("existing_etf_0900",align(r9,True),panel.sector_overnight_return)
    z=np.log(mark(525)/lag)/sigma
    verify("new_stock_0845",align(z),stocks.x_raw)
    verify("new_etf_0845",align(z.clip(-5,5),True),stocks.s_gap)
    verify("new_SPY_0845",z.SPY,market.m_gap)
    verify("new_stock_age",align(525-mark(525,"end")),stocks.x_age)
    verify("new_etf_age",align(525-mark(525,"end"),True),stocks.s_age)
    verify("new_stock_breadth",np.sign(z[list(mapping)]).mean(axis=1).abs(),market.m_breadth)
    verify("new_stock_fresh_count",mark(525,"end")[list(mapping)].eq(525).sum(axis=1),market.m_fresh)
    verify("new_early_plus_response",market.m_early+market.m_resp,market.m_gap)
    exact=z.where(mark(525,"end").eq(525))
    verify("fresh_stock",align(exact),fresh.x_raw)
    verify("fresh_fund",align(exact.clip(-5,5),True),fresh.s_gap)
    verify("fresh_SPY",exact.SPY,mf.m_gap)
    verify("fresh_path",stocks.x_path.where(stocks.x_age.eq(0)),fresh.x_path)
    verify("fresh_breadth",np.sign(exact[list(mapping)]).mean(axis=1).abs(),mf.m_breadth)
    verify("fresh_stock_count",market.m_fresh,mf.m_n)
    verify("fresh_fund_count",exact[sorted(set(mapping.values()))].count(axis=1),mf.m_fund_n)
    subset=[]
    for (day,sector),frame in fresh.reset_index().groupby([DATE,"sector"]):
        values=frame.x_gap.to_numpy()
        array=np.broadcast_to(values,(len(values),len(values))).copy()
        np.fill_diagonal(array,np.nan)
        count=np.isfinite(array).sum(1)
        expected=np.nansum(array,axis=1)/np.where(count>=2,count,np.nan)
        subset.append(np.c_[np.abs(expected),frame.s_common])
    values=np.concatenate(subset)
    verify("fresh_peer_shock",values[:,0],values[:,1])
    summary=[]
    for (sector,name),sample in stocks.reset_index().groupby(["sector","stock"]):
        summary.append(dict(sector=sector,stock=name,days=len(sample),available=sample.x_age.count(),
                            latest=sample.x_age.eq(0).sum(),older_than_hour=sample.x_age.gt(60).sum(),
                            exact_response=sample.x_resp_abs.count(),fund=sample.s_gap.count(),
                            clipped=sample.x_raw.abs().gt(5).sum()))
    csv(DOC/"by_stock.csv",summary)
    csv(DOC/"verification.csv",stats)
    print(pd.DataFrame(stats).to_string(index=False))


if __name__=="__main__":
    run()
