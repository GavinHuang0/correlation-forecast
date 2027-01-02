"""Validate archived event outcomes against official BLS and FOMC releases."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from html import unescape
import re
import argparse
from urllib.request import Request,urlopen
import time
import pandas as pd

from scripts.macro_calendar import DEST,RAW,KEYS,common,csv

FED="https://www.federalreserve.gov/newsevents/pressreleases/monetary{}a.htm"


def fetch(day):
    path=RAW/"fed"/(day+".html")
    if path.exists():
        return
    url=FED.format(day.replace("-",""))
    request=Request(url,headers={"User-Agent":"Historical economic release archive research"})
    with urlopen(request,timeout=30) as response:
        body=response.read()
    path.write_bytes(body)
    time.sleep(.4)


def rate(label):
    return float(sum(Fraction(part) for part in label.strip().split("-")))


def parse(html,day):
    clean=unescape(re.sub(r"<[^>]*>"," ",html)).translate(str.maketrans({"‑":"-","‐":"-","–":"-","−":"-"}))
    clean=" ".join(clean.split())
    dt=pd.Timestamp(day).strftime("%B %d, %Y")
    if dt not in clean and dt.replace(" 0"," ") not in clean:
        raise ValueError("Unexpected date "+day)
    if not re.search(r"for release at 2:00 p\.m\.",clean,re.I):
        raise ValueError("Unexpected time "+day)
    phrase=re.search(r"target range for the federal funds rate.{0,105}?\b([0-9/-]+) to ([0-9/-]+) percent",clean,re.I)
    if not phrase:
        raise ValueError("Missing target range "+day)
    low,high=map(rate,phrase.groups())
    if not high-low==.25:
        raise ValueError("Unusual target width "+day)
    return high


def main(download):
    src=DEST/"consensus.csv"
    bls=DEST.parent/"bls/prints.csv"
    d=pd.read_csv(src,dtype={"release_time_et":str})
    days=d.loc[d.indicator.eq("fed"),"release_date"]
    if download:
        (RAW/"fed").mkdir(exist_ok=True,parents=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(fetch,days))
    rows=[]
    files=[src,bls]
    for day in days:
        path=RAW/"fed"/(day+".html")
        files.append(path)
        val=parse(path.read_text(encoding="utf-8"),day)
        rows.append(dict(release_date=day,indicator="fed",period=None,release_time_et="14:00",actual=val,
                         source_url=FED.format(day.replace("-",""))))
    official=pd.concat([pd.read_csv(bls),pd.DataFrame(rows)],ignore_index=True)
    cross=d.merge(official,on=KEYS+["period","release_time_et"],how="outer",validate="1:1",suffixes=("","_official"))
    if (len(cross)!=352 or not cross.actual.eq(cross.actual_official).all() or
            not cross.ff_actual.eq(cross.actual_official).all()):
        raise ValueError("A first print or release key does not match")
    output=DEST/"verification.csv"
    csv(output,cross[KEYS+["release_time_et","period","actual","ff_actual","actual_official",
                            "forecast","ff_forecast","source_url_official"]])
    files.append(output)
    common.atomic_json(DEST/"verification.json",dict(rows=len(cross),fed=len(rows),bls=len(official)-len(rows),
                       files={k.as_posix():common.sha256_file(k) for k in files}))
    print("Verified",len(cross),"rows including",len(rows),"FOMC statements")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    main(parser.parse_args().fetch)
