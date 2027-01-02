"""Audit three public monthly Parquet snapshots using ticker and timestamp columns only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scripts.learning_source import Ranges, REV

SIZES = {"2005-01":233281262, "2008-10":326687700, "2015-01":263950179}
CLOSED = {"2005-01":[17], "2008-10":[], "2015-01":[1,19]}
OUT = Path("experiments/forecast_transfer/weighting/history/sources")
CONFIG = json.loads(Path("config/price_expansion.json").read_bytes())
GROUPS = CONFIG["sectors"]
NAMES = ["SPY","MWD","IGW"] + [t for g in GROUPS for t in [g["benchmark"],*g["stocks"],*g["add"]]]
LIMIT = 117_000_000


def metadata(month):
    size = SIZES[month]
    reader = Ranges(month,size,2000000)
    reader.seek(size-8)
    end = reader.read(8)
    if end[-4:] != b"PAR1":
        raise ValueError("Not Parquet")
    length = int.from_bytes(end[:4],"little")
    reader.seek(size-8-length)
    # Read only the footer, avoiding the default 64 KiB read into the final data page.
    meta = pq.read_metadata(io.BytesIO(b"PAR1"+reader.read(length)+end))
    tasks=[]
    for i in range(meta.num_row_groups):
        rg=meta.row_group(i)
        spans={}
        for j in range(rg.num_columns):
            c=rg.column(j)
            if c.path_in_schema in ("ticker","timestamp"):
                start=min(v for v in [c.dictionary_page_offset,c.data_page_offset] if v is not None)
                spans[c.path_in_schema]=(start,c.total_compressed_size)
        if len(spans)!=2:
            raise ValueError("Missing expected columns")
        tasks.append((month,meta,i,spans))
    return month,reader.received,tasks


def census(job):
    month,meta,i,spans=job
    class Restricted(Ranges):
        def read(self,n=-1):
            if (self.pos,n) not in spans.values():
                raise ValueError(f"Unexpected column read {self.pos} {n}, allowed {spans}")
            return super().read(n)
    reader=Restricted(month,SIZES[month],sum(n for _,n in spans.values()))
    parquet=pq.ParquetFile(reader,metadata=meta,pre_buffer=False)
    col=parquet.read_row_group(i,columns=["ticker"],use_threads=False)["ticker"]
    hits=np.flatnonzero(pc.is_in(col,value_set=pa.array(NAMES)).to_numpy())
    return month,parquet,reader,i,hits,col.take(hits).to_pylist(),spans["timestamp"][1]


def extract(task):
    month,parquet,reader,i,hits,names,n=task
    ts=parquet.read_row_group(i,columns=["timestamp"],use_threads=False)["timestamp"].take(hits)
    frame=pd.DataFrame({"ticker":names},index=pd.DatetimeIndex(ts.to_pandas()).tz_convert("America/New_York"))
    return month,n,frame


def symbol(month,name):
    if name in ["AVGO","MPC","ABBV","PSX"] and month<"2015-01":
        return None
    if name=="MS" and month=="2005-01":
        return "MWD"
    if name=="SOXX" and month<"2010-10":
        return "IGW"
    return name


def summarize(month,frames):
    dates=pd.bdate_range(month+"-01",pd.Timestamp(month+"-01")+pd.offsets.MonthEnd())
    dates=dates[~dates.day.isin(CLOSED[month])]
    df=pd.concat(frames).sort_index()
    regular=df.between_time("09:30","16:00",inclusive="left")
    if set(regular[regular.ticker=="SPY"].index.tz_localize(None).normalize()) != set(dates):
        raise ValueError("Calendar mismatch")
    stats,ok={},{}
    for name in NAMES:
        obs=regular[regular.ticker==name].index.tz_localize(None)
        bins=obs.floor("15min").unique()
        n=bins.normalize().value_counts().reindex(dates,fill_value=0)
        ok[name]=n.eq(26).to_numpy()
        stats[name]=dict(month=month,ticker=name,mapped_as=symbol(month,name),
                        rows_all_hours=int(df.ticker.eq(name).sum()),sessions=len(dates),
                        expected_bins=26*len(dates),bins=len(bins),full_days=int(ok[name].sum()),
                        duplicates=int(obs.duplicated().sum()),
                        final_minutes=int(obs[obs.minute%15==14].nunique()))
    sectors=[]
    for group in GROUPS:
        originals,adds=group["stocks"],group["add"]
        basket=[*originals,*adds]
        def complete(names):
            return np.logical_and.reduce([ok.get(symbol(month,name),np.zeros(len(dates),bool))
                                          for name in names])
        fund=group["benchmark"]
        fixed=complete([fund,*originals])
        allten=complete([fund,*basket])
        stocks=np.stack([complete([name]) for name in basket]).sum(axis=0)
        for design,valid in [("original_six_plus_fund",fixed),("all_ten_plus_fund",allten),
                             ("any_six_plus_fund",complete([fund]) & (stocks>=6))]:
            sectors.append(dict(month=month,sector=group["name"],design=design,days=len(dates),
                      fund=symbol(month,fund),days_complete=int(valid.sum()),
                      windows_5_complete=int(np.lib.stride_tricks.sliding_window_view(valid,5).all(axis=1).sum()),
                      windows_5_possible=len(dates)-4,minimum_complete_stocks=int(stocks.min()),
                      maximum_complete_stocks=int(stocks.max())))
    return list(stats.values()),sectors


def main():
    start=time.monotonic()
    frames={m:[] for m in SIZES}
    with ThreadPoolExecutor(max_workers=8) as pool:
        info=list(pool.map(metadata,SIZES))
        jobs=[j for _,_,tasks in info for j in tasks]
        size={m:n for m,n,_ in info}
        total=sum(size.values())+sum(spans["ticker"][1] for _,_,_,spans in jobs)
        if total>LIMIT:
            raise ValueError("Sample too large")
        relevant=[]
        for task in pool.map(census,jobs):
            size[task[0]]+=task[2].received
            if task[5]:
                relevant.append(task)
        total=sum(size.values())+sum(task[-1] for task in relevant)
        print("Ticker census",size,len(relevant),total,flush=True)
        if total>LIMIT:
            raise ValueError("Compressed data exceeds budget")
        for k,(m,n,frame) in enumerate(pool.map(extract,relevant)):
            frames[m].append(frame)
            size[m]+=n
            if k%10==0:
                print(k+1,len(relevant),sum(size.values()),flush=True)
    assert sum(size.values())==total
    stocks,sectors=[],[]
    for m,parts in frames.items():
        one,two=summarize(m,parts)
        stocks.extend(one)
        sectors.extend(two)
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(stocks).to_csv(OUT/"coverage.csv",index=False)
    pd.DataFrame(sectors).to_csv(OUT/"sectors.csv",index=False)
    pd.DataFrame([dict(month=m,bytes_read=n,revision=REV) for m,n in size.items()]).to_csv(OUT/"bytes.csv",index=False)
    print(size, round(time.monotonic()-start),flush=True)


if __name__=="__main__":
    main()
