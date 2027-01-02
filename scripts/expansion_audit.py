"""Audit exact exchange grids and compare a small current SIP sample to saved controls."""
import argparse
import json

import numpy as np
import pandas as pd

from scripts import forecast_transfer as ft
from scripts.expansion_prices import CAL, CONFIG, ROOT, FEED, api, symbols

DEST = ft.ROOT/"expansion/prices"
ORIGINAL = api.DEFAULT_OUTPUT_DIR/"15min/sip/all"


def read(path):
    return pd.read_csv(path,usecols=["trade_date","timestamp_utc","open","close","volume"],
                       parse_dates=["timestamp_utc"])


def returns(x):
    log_close = np.log(x.close.to_numpy(float))
    return np.diff(log_close,prepend=np.log(x.open.iloc[0]))


def check_overlap(cal):
    """Two consecutive full sessions per year. Store only aggregate differences."""
    client = api.AlpacaClient(api.load_credentials(api.DEFAULT_ENV_FILE),request_pause=2.)
    selected = [group["stocks"][0] for group in api.load_universe(CONFIG)["sectors"]]
    records = []
    for chunk in api.yearly_chunks(api.DEFAULT_START,api.DEFAULT_END):
        dt = sorted(day for day in cal if day.year==chunk.start.year and day.month==6)[:2]
        start,end = api.request_bounds(api.DateChunk(*dt))
        params = dict(symbols=",".join(selected),**FEED,sort="asc",start=start,end=end,limit=api.PAGE_LIMIT)
        result,request_id = client.get_json(params)
        if result.get("next_page_token"):
            raise ValueError("Unexpected second page")
        for ticker in selected:
            old = read(ORIGINAL/ticker/f"{chunk.label}.csv.gz")
            old = old[old.trade_date.isin([str(x) for x in dt])].reset_index(drop=True)
            batch = [api.normalize_bar(ticker,bar) for bar in result["bars"][ticker]
                     if api.is_regular_session_bar(api.parse_timestamp(bar["t"]),cal)]
            current = pd.DataFrame(batch)
            current.timestamp_utc = pd.to_datetime(current.timestamp_utc,utc=True)
            aligned = (len(old)==len(current)==52 and (old.timestamp_utc==current.timestamp_utc).all())
            rec = dict(year=dt[0].year,stock=ticker,start=dt[0],end=dt[-1],old_bars=len(old),
                       current_bars=len(current),aligned=aligned,request_id=request_id)
            if aligned:
                old_r,new_r = returns(old),returns(current)
                difference = np.abs(new_r-old_r)*1e4
                rec.update(median_abs_bp=np.median(difference),max_abs_bp=np.max(difference),
                           corr=np.corrcoef(old_r,new_r)[0,1],
                           median_price_ratio=np.median(current.close/old.close),
                           same_volume=(current.volume==old.volume).sum())
            records.append(rec)
        print("Overlap",dt[0],flush=True)
    ft.csv(DEST/"overlap.csv",records)


def coverage(cal):
    times = {str(d):pd.date_range(str(d)+" "+str(session.open_time),
                    str(d)+" "+str(session.close_time),freq="15min",inclusive="left",
                    tz="America/New_York").tz_convert("UTC") for d,session in cal.items()}
    expected = pd.DatetimeIndex(np.concatenate([idx.asi8 for idx in times.values()]),tz="UTC",
                                dtype=next(iter(times.values())).dtype)
    counts = pd.Series({day:len(slots) for day,slots in times.items()})
    if len(cal)!=2637 or set(counts)!={14,26}:
        raise ValueError("Changed calendar")
    detail,summary = [],[]
    for sym in symbols():
        prices = pd.concat([read(ROOT/"15min/sip/all"/sym/f"{c.label}.csv.gz")
                           for c in api.yearly_chunks(api.DEFAULT_START,api.DEFAULT_END)],ignore_index=True)
        if prices.timestamp_utc.duplicated().any() or not prices.timestamp_utc.isin(expected).all():
            raise ValueError(f"Unexpected or duplicate price {sym}")
        actual = prices.groupby("trade_date").size().reindex(counts.index,fill_value=0)
        gap = counts-actual
        if gap.min()<0:
            raise ValueError("Invalid date label")
        for day in gap[gap>0].index:
            detail.append(dict(stock=sym,date=day,missing=gap[day],expected=counts[day]))
        summary.append(dict(stock=sym,bars=len(prices),expected=len(expected),missing=int(gap.sum()),
                complete_days=int(gap.eq(0).sum()),incomplete_days=int(gap.gt(0).sum()),
                absent_days=int(actual.eq(0).sum()),fraction=len(prices)/len(expected)))
    ft.csv(DEST/"coverage.csv",summary)
    ft.csv(DEST/"gaps.csv",pd.DataFrame(detail,columns=["stock","date","missing","expected"]))
    counts = pd.DataFrame(summary).drop(columns=["stock","fraction"]).sum()
    print(counts)
    print("Overall coverage",counts.bars/counts.expected)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlap",action="store_true",help="Optional read-only Alpaca comparison")
    calendar = api.normalize_market_calendar(json.loads(CAL.read_text(encoding="utf-8"))["sessions"])
    if parser.parse_args().overlap:
        check_overlap(calendar)
    else:
        coverage(calendar)
