"""1F private pilot. Read selected public Parquet column ranges with a byte ceiling.

Prices stay in the local ignored outputs directory. This reader takes no credentials.
"""
import io
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from scripts.learning_source import BASE, REV, ET

DEST = Path("experiments/forecast_transfer/adaptation/pilot")
DATA = Path("outputs/forecast_transfer/adaptation/pilot")
GROUPS = {s["name"]: [*s["stocks"], s["benchmark"]] for s in
          json.loads(Path("config/price_universe.json").read_bytes())["sectors"]
          if s["name"] in ("Financials", "Industrials")}
NAMES = sum(GROUPS.values(), [])
assert len(NAMES)==14
MONTHS = ["2016-01", *[f"2015-{j:02}" for j in range(12,0,-1)],
          "2008-10", "2008-09", "2008-08", "2008-11", "2008-12"]
MAX_BYTES = 1_450_000_000


class PublicMonth:
    def __init__(self, month, remaining):
        self.month = month
        self.received = 0
        self.limit = remaining
        self.lock = threading.Lock()
        self.file_size = None
        self.chunk(0,1)
        tail = self.chunk(self.file_size-65536,65536)
        n = int.from_bytes(tail[-8:-4],"little")
        if tail[-4:] != b"PAR1" or n+8 > len(tail):
            raise ValueError("Unrecognized footer")
        self.meta = pq.read_metadata(io.BytesIO(b"PAR1"+tail[-n-8:]))

    def chunk(self, start, size):
        span = f"{start}-{start+size-1}"
        req = urllib.request.Request(f"{BASE}/ohlcv_{self.month}.parquet",
            headers={"Range": f"bytes={span}"})
        for attempt in range(3):
            with self.lock:
                if size+self.received > self.limit:
                    raise ValueError("Pilot transfer limit")
                self.received += size
            try:
                with urllib.request.urlopen(req, timeout=45) as response:
                    cr = response.getheader("Content-Range","")
                    if response.status != 206 or not cr.startswith(f"bytes {span}/"):
                        raise ValueError("Invalid response range")
                    if self.file_size is None:
                        self.file_size = int(cr.split("/")[-1])
                    if cr != f"bytes {span}/{self.file_size}":
                        raise ValueError("File size changed")
                    payload = response.read(size)
                    if len(payload) != size:
                        raise IOError("Truncated response")
                    return payload
            except OSError as exc:
                if getattr(exc,"code",0) in (401,403,404) or attempt==2:
                    raise
                time.sleep((attempt+1)*(12 if getattr(exc,"code",0)==429 else 1))

    def span(self, group, cols):
        g = self.meta.row_group(group)
        ranges = []
        for name in cols:
            col = g.column(self.meta.schema.names.index(name))
            off = min(i for i in (col.dictionary_page_offset,col.data_page_offset) if i is not None)
            ranges.append((off, off+col.total_compressed_size))
        if sum(r-l for l,r in ranges) != ranges[-1][1]-ranges[0][0]:
            raise ValueError("Noncontiguous columns")
        return ranges[0][0], ranges[-1][1]-ranges[0][0]

    def read(self, group, cols):
        off, size = self.span(group,cols)
        src = self.chunk(off,size)
        class Window(io.BytesIO):
            def seek(self, pos, whence=0):
                if whence == 0:
                    return super().seek(pos-off)+off
                return super().seek(pos,whence)+off
            def tell(self):
                return super().tell()+off
        tab = pq.ParquetFile(Window(src),metadata=self.meta,pre_buffer=False)
        return tab.read_row_group(group,columns=cols,use_threads=False)

    def tickers(self,i):
        col = self.read(i,["ticker"])["ticker"]
        ix = np.flatnonzero(pc.is_in(col,value_set=pa.array(NAMES)).to_numpy())
        return i,ix,col.take(ix).to_numpy()

    def extract(self,job):
        i,ix,cols = job
        return i,self.read(i,cols).take(ix).to_pandas()


def aggregate(d):
    d = d.set_index("timestamp").tz_convert(ET).between_time("09:30","16:00",inclusive="left").sort_index()
    if d.reset_index().duplicated(["ticker","timestamp"]).any():
        raise ValueError("Duplicate minutes")
    if not np.isfinite(d[["open","close"]]).all().all() or (d[["open","close"]]<=0).any().any():
        raise ValueError("Invalid prices")
    d["last_minute"] = d.index.minute % 15
    d["bin"] = d.index.tz_localize(None).floor("15min")
    return d.groupby(["ticker","bin"],as_index=False).agg(
        open=("open","first"),close=("close","last"),minutes=("open","size"),
        first=("last_minute","first"),last=("last_minute","last"))


def run():
    DATA.mkdir(parents=True,exist_ok=True)
    DEST.mkdir(parents=True,exist_ok=True)
    total=0
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=10) as pool:
        for m in MONTHS:
            logfile=DATA/(m+".json")
            outfile=DATA/(m+".parquet")
            if logfile.exists() and outfile.exists():
                total+=json.loads(logfile.read_bytes())["bytes"]
                continue
            if total > MAX_BYTES-15000000:
                break
            x=PublicMonth(m,MAX_BYTES-total)
            hits={i:(ix,v) for i,ix,v in pool.map(x.tickers,range(x.meta.num_row_groups)) if len(ix)}
            jobs=[(i,ix,c) for i,(ix,_) in hits.items() for c in (["timestamp","open"],["close"])]
            estimate=sum(x.span(i,cols)[1] for i,_,cols in jobs)
            print(m,len(hits),estimate,total,round(time.monotonic()-start),flush=True)
            if total+x.received+estimate>MAX_BYTES:
                total+=x.received
                break
            parts={i:[pd.Series(v,name="ticker")] for i,(_,v) in hits.items()}
            for i,frame in pool.map(x.extract,jobs):
                parts[i].append(frame)
            df=aggregate(pd.concat([pd.concat(v,axis=1) for v in parts.values()],ignore_index=True))
            print(m,len(df),df.ticker.nunique(),x.received,round(time.monotonic()-start),flush=True)
            df.to_parquet(outfile,index=False)
            logfile.write_text(json.dumps(dict(month=m,bytes=x.received,groups=len(hits),bars=len(df),
                                            tickers=df.ticker.nunique(),revision=REV)))
            total+=x.received
    pd.DataFrame([json.loads(p.read_bytes()) for p in sorted(DATA.glob("????-??.json"))]).to_csv(
        DEST/"transfer.csv",index=False)
    print("Total billed bytes",total,flush=True)


if __name__=="__main__":
    run()
