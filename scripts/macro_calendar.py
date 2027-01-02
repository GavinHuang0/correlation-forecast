"""3A. Align two retrospective consensus archives to official US release dates."""
import argparse
import hashlib
from pathlib import Path
from datetime import datetime
import re
from urllib.request import urlopen

import pandas as pd
from scripts.forecast_transfer import OUT, ROOT, common, csv

DEST=ROOT/"macro/calendar"
RAW=OUT/"macro/calendar/raw"
DATES=Path("data/external/official-quant/macro_release_calendar.csv")
SOURCES={
    "investing":("investing.csv","https://huggingface.co/datasets/thomas819/eurusd-dax-calendar-data/resolve/bd0d806d09be1380fbac69cbbf3dac6119745168/calendar.csv",
                 "b81c0371c79457e0f24e4dc52b7fd3362ca1579693a3c287c50fed4da197af5d"),
    "forex":("forex.zip","https://www.kaggle.com/api/v1/datasets/download/seyyedalimajedi/forexfactory-news-csv?datasetVersionNumber=1",
             "a67d6bc93c5f6df5870164ec35ce384e4518a9a25ac3ac790feb47e48db1cd9b")}
INV={"Nonfarm Payrolls":"nfp","Unemployment Rate":"unemployment","Fed Interest Rate Decision":"fed",
     "CPI (MoM)":"cpi","Core CPI (MoM)":"core_cpi","PPI (MoM)":"ppi","Core PPI (MoM)":"core_ppi"}
FF={"Non-Farm Employment Change":"nfp","Unemployment Rate":"unemployment","Federal Funds Rate":"fed",
    "CPI m/m":"cpi","Core CPI m/m":"core_cpi","PPI m/m":"ppi","Core PPI m/m":"core_ppi"}
GROUPS={"Consumer Price Index for ":["cpi","core_cpi"],"Producer Price Index for ":["ppi","core_ppi"],
        "Employment Situation for ":["nfp","unemployment"],"Scheduled FOMC policy decision":["fed"]}
KEYS=["release_date","indicator"]
START,END="2022-01-01","2026-06-30"


def acquire(fetch):
    RAW.mkdir(exist_ok=True,parents=True)
    for filename,url,digest in SOURCES.values():
        file=RAW/filename
        if fetch and not file.exists():
            with urlopen(url,timeout=90) as response:
                body=response.read()
            if hashlib.sha256(body).hexdigest()!=digest:
                raise ValueError("Unexpected download "+filename)
            file.write_bytes(body)
        if common.sha256_file(file)!=digest:
            raise ValueError("Source mismatch "+filename)


def value(label,indicator):
    if label=="":
        return None
    if indicator=="fed" and label=="<0.25%":
        return .25
    suffix="K" if indicator=="nfp" else "%"
    if not re.fullmatch(r"-?\d+(?:\.\d+)?"+suffix,label):
        raise ValueError(f"Unexpected {indicator} units: {label}")
    return float(label[:-1])


def official():
    records=[]
    for row in pd.read_csv(DATES,dtype=str).itertuples():
        day=row.release_date
        # The August 2025 notation vote is not a target-rate decision.
        if not START<=day<=END or day=="2025-08-22":
            continue
        for prefix,keys in GROUPS.items():
            if row.event_name.startswith(prefix):
                for k in keys:
                    ref=None if k=="fed" else datetime.strptime(row.event_name[len(prefix):],"%B %Y").strftime("%Y-%m")
                    records.append(dict(release_date=day,indicator=k,release_time_et=row.release_time_et,
                                        period=ref,clock_url=row.source_url))
    return pd.DataFrame(records)


def row(src,day,when,name,key,fields,locator):
    data={f:value(x,key) for f,x in zip(["actual","forecast","previous"],fields,strict=True)}
    return dict(release_date=day,indicator=key,source=src,source_url=SOURCES[src][1],event=name,
                source_time=when,source_row=locator,units="thousands" if key=="nfp" else "pct_points",**data)


def investing():
    day=""
    for i,line in enumerate((RAW/"investing.csv").read_text(encoding="utf-8").splitlines(),start=1):
        a=line.split(";")
        if re.fullmatch(r"\w+, \w+ \d+, 20\d\d",a[0]):
            day=datetime.strptime(a[0],"%A, %B %d, %Y").strftime("%Y-%m-%d")
        if START<=day<=END and len(a)>=3 and a[1]=="US":
            label=re.sub(r" \([A-Z][a-z]{2}\)$","",a[2])
            if label in INV:
                yield row("investing",day,a[0],a[2],INV[label],a[3:],str(i))


def forex():
    table=pd.read_csv(RAW/"forex.zip",dtype=str,keep_default_na=False)
    d=table[table.Currency.eq("USD")&table.Date.between(START,END)&table.Event.isin(FF)]
    for a in d.itertuples():
        yield row("forex",a.Date,a.Time,a.Event,FF[a.Event],[a.Actual,a.Forecast,a.Previous],a.Event_ID)


def main(fetch=False):
    acquire(fetch)
    data=pd.DataFrame([*investing(),*forex()])
    schedule=official()
    without=data[data.forecast.isna()]
    missing={("2025-12-16","nfp"),("2026-01-14","ppi"),("2026-01-14","core_ppi")}
    if len(without)!=6 or set(zip(without.release_date,without.indicator))!=missing:
        raise ValueError("Unexpected unsurveyed release")
    files=[DATES,*[RAW/f for f,_,_ in SOURCES.values()]]
    def save(key,d):
        path=DEST/(key+".csv")
        csv(path,d)
        files.append(path)
    save("unsurveyed",without)
    tables={}
    for key,frame in data.dropna(subset=["forecast"]).groupby("source"):
        x=schedule.merge(frame,on=KEYS,how="outer",validate="1:1",indicator=True)
        absent=x[x._merge.ne("both")]
        if len(absent)!=2 or set(absent.indicator)!={"cpi","core_cpi"} or not absent.release_date.eq("2025-12-18").all():
            raise ValueError(f"Unmatched releases {absent[KEYS]}")
        x=x[x._merge.eq("both")].drop(columns="_merge").sort_values(KEYS)
        if key=="investing":
            monthly=x.loc[x.indicator.ne("fed")]
            month=monthly.event.str.extract(r" \(([A-Z][a-z]{2})\)$")[0]
            if not month.eq(pd.to_datetime(monthly.period,format="%Y-%m").dt.strftime("%b")).all():
                raise ValueError("Unexpected reference month")
        tables[key]=x
        save(key,x)
    d=tables["investing"].merge(tables["forex"][KEYS+["forecast","actual","previous","source_row"]],
         on=KEYS,validate="1:1",suffixes=("","_ff"))
    d=d.rename(columns={k+"_ff":"ff_"+k for k in ("forecast","actual","previous","source_row")})
    d["same_forecast"]=d.forecast.eq(d.ff_forecast)
    d["same_actual"]=d.actual.eq(d.ff_actual)
    d["vintage_verified"]=False
    if len(d)!=352 or d[["forecast","actual","ff_forecast","ff_actual"]].isna().any().any():
        raise ValueError("Incomplete dual-source ledger")
    save("consensus",d)
    summary=d.groupby("indicator").agg(n=("actual","size"),actual_matches=("same_actual","sum"),
               forecast_matches=("same_forecast","sum"),first=("release_date","min"),last=("release_date","max"))
    print(summary.to_string())
    save("coverage",summary.reset_index())
    common.atomic_json(DEST/"audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in files},
                                               sources=SOURCES))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    main(parser.parse_args().fetch)
