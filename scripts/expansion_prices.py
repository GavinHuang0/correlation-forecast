"""Isolated training-only SIP archive for 1B.1. One retrieval feeds both sessions."""
import argparse
import csv
import gzip
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, time as clock
from pathlib import Path

from scripts import fetch_alpaca_bars as api

CONFIG = Path("config/price_expansion.json")
CAL = Path("data/prices/alpaca/calendar/2016-01-01_2026-06-30.json")
ROOT = Path("data/prices/expansion")
FIRST_EXT = date(2022, 11, 1)
FEED = dict(feed="sip", adjustment="all", timeframe="15Min")
LOCK = threading.Lock()
STOP = threading.Event()
LAST = 0.
# BNY began trading under the new label on May 21, 2026. Retain BK as the panel key.
RENAME = {"BK":("2026-05-20","BNY")}


def symbols():
    old = api.load_universe(api.DEFAULT_CONFIG)["sectors"]
    sectors = api.load_universe(CONFIG)["sectors"]
    if [{k:g[k] for k in ("name","benchmark","stocks")} for g in sectors] != old:
        raise ValueError("Evaluation set changed")
    tickers = [s for g in sectors for s in g["add"]]
    if (len(set(tickers)) != 20 or any(len(g["add"])!=4 for g in sectors)
            or any(not t.isalpha() or not t.isupper() for t in tickers)
            or set(tickers).intersection(api.symbols_from_universe(api.load_universe(api.DEFAULT_CONFIG)))):
        raise ValueError("Invalid additions")
    return tickers


class Client(api.AlpacaClient):
    def get_json(self, params):
        global LAST
        if params["symbols"] in RENAME and params["end"][:10] > RENAME[params["symbols"]][0]:
            params = dict(params,asof=RENAME[params["symbols"]][0])
        with LOCK:
            if STOP.is_set():
                raise RuntimeError("Download stopped")
            time.sleep(max(0, LAST+.35-time.monotonic()))
            LAST = time.monotonic()
        try:
            return super().get_json(params)
        except api.AlpacaDownloadError as exc:
            if any(k in str(exc) for k in ("HTTP 401","HTTP 403")):
                STOP.set()
            raise

    def bars(self, *args, **kwargs):
        self.captured = super().bars(*args, **kwargs)
        if not self.captured[0]:
            raise ValueError("No bars returned")
        return self.captured


def separate(symbol, raw, sessions, chunk):
    extended = []
    for bar in raw:
        stamp = api.parse_timestamp(bar["t"]).astimezone(api.NEW_YORK)
        day, at = stamp.date(), stamp.time()
        if not chunk.start <= day <= chunk.end or day < FIRST_EXT or day not in sessions:
            continue
        if clock(4) <= at < clock(9):
            name = "premarket"
        elif sessions[day].close_time <= at < clock(20):
            name = "aftermarket"
        else:
            continue
        extended.append(dict(api.normalize_bar(symbol, bar),session=name))
    api.validate_rows(extended,regular_only=False)
    return extended


def download(symbol,chunk,sessions,digest,creds):
    client = Client(creds,request_pause=0,retries=5,timeout=75)
    path,meta = api.output_paths(ROOT,**FEED,symbol=symbol,chunk=chunk)
    ext = ROOT/"extended"/symbol/f"{chunk.start.year}.csv.gz"
    info = ext.with_name(f"{chunk.start.year}.manifest.json")
    need_ext = chunk.end >= FIRST_EXT
    alias = RENAME.get(symbol) if symbol in RENAME and str(chunk.end)>RENAME[symbol][0] else None
    if (api.manifest_is_complete(path,meta)
           and (not alias or json.loads(meta.read_text()).get("symbol_asof")==alias[0])
           and (not need_ext or (ext.exists() and info.exists()
                and api.sha256_file(ext)==json.loads(info.read_text())["csv_sha256"]
                and (not alias or json.loads(info.read_text()).get("symbol_asof")==alias[0])))):
        return "cached"
    report = api.download_chunk(client,symbol=symbol,chunk=chunk,**FEED,regular_only=True,
                   output_dir=ROOT,overwrite=True,sessions=sessions,calendar_path=CAL,calendar_sha256=digest)
    raw,ids = client.captured
    if not report["row_count"]:
        raise RuntimeError(f"Empty regular session {symbol} {chunk}")
    if alias:
        manifest = json.loads(meta.read_text())
        if manifest["trading_date_count"] != sum(chunk.start<=d<=chunk.end for d in sessions):
            raise ValueError(f"Unresolved ticker change for {symbol}")
        api.write_json_atomic(meta,dict(manifest,symbol_asof=alias[0],next_symbol=alias[1]))
    if need_ext:
        rows = separate(symbol,raw,sessions,chunk)
        ext.parent.mkdir(exist_ok=True,parents=True)
        tmp = ext.with_suffix(".part")
        with gzip.open(tmp,"wt",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=[*api.CSV_COLUMNS,"session"])
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp,ext)
        api.write_json_atomic(info,dict(symbol=symbol,rows=len(rows),csv_sha256=api.sha256_file(ext),
            calendar_sha256=digest,request_ids=ids,raw_rows=len(raw),symbol_asof=alias[0] if alias else None,**FEED,
            windows_et=["04:00 <= bar_start < 09:00","official close <= bar_start < 20:00"]))
    return f"{report['row_count']} rth bars {len(ids)} pages"


def main(only_renamed=False):
    sessions = api.normalize_market_calendar(json.loads(CAL.read_text())["sessions"])
    digest = api.sha256_file(CAL)
    creds = api.load_credentials(api.DEFAULT_ENV_FILE)
    chunks = api.yearly_chunks(api.DEFAULT_START,api.DEFAULT_END)
    jobs = [(s,c) for s in symbols() for c in chunks
            if not only_renamed or (s in RENAME and str(c.end)>RENAME[s][0])]
    errors = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(download,s,c,sessions,digest,creds):(s,c.label) for s,c in jobs}
        for i,task in enumerate(as_completed(futures),1):
            key = futures[task]
            try:
                result=task.result()
                if i<=3 or i%10==0:
                    print(i,len(jobs),key,result,flush=True)
            except Exception as exc:
                print("error",key,str(exc)[:210],flush=True)
                errors.append(key)
                if STOP.is_set() or len(errors)>=6:
                    STOP.set()
                    for job in futures:
                        job.cancel()
                    break
    if errors:
        raise RuntimeError(f"Failed chunks {errors}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--only-renamed",action="store_true")
    main(parser.parse_args().only_renamed)
