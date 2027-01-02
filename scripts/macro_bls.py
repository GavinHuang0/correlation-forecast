"""Experiment 3A. Check the extracted BLS releases and create the first-print ledger."""
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts.forecast_transfer import csv, common

ROOT = Path("experiments/forecast_transfer/macro/bls")
CALENDAR = Path("data/external/official-quant/macro_release_calendar.csv")
INPUT = ROOT/"releases.csv"
VALIDATION = ROOT/"validation.csv"
PREFIX = {"cpi":"Consumer Price Index for ", "ppi":"Producer Price Index for ",
          "empsit":"Employment Situation for "}
PAIRS = {"cpi":("cpi","core_cpi"),"ppi":("ppi","core_ppi"),"empsit":("nfp","unemployment")}


def expected(cal):
    rows = []
    for x in cal.itertuples():
        if x.source!="BLS" or not "2022-01-01"<=x.release_date<="2026-06-30":
            continue
        for key, name in PREFIX.items():
            if x.event_name.startswith(name):
                period = datetime.strptime(x.event_name[len(name):],"%B %Y").strftime("%Y-%m")
                suffix = datetime.strptime(x.release_date,"%Y-%m-%d").strftime("%m%d%Y")
                url = f"https://www.bls.gov/news.release/archives/{key}_{suffix}.htm"
                rows.append(dict(release_date=x.release_date,release_time_et=x.release_time_et,
                                 period=period,kind=key,source_url=url))
    return pd.DataFrame(rows)


def build(d,cal):
    e = expected(cal)
    if len(e)!=159 or e.duplicated(["kind","period"]).any():
        raise ValueError("Inconsistent calendar")
    if not d.release_id.str.fullmatch(r"USDL-\d{2}-\d{4}").all() or not d.release_id.is_unique:
        raise ValueError("Missing or duplicated publication number")
    if len(e.merge(d,validate="1:1"))!=len(d) or len(d)!=len(e):
        raise ValueError("Different publication date, time, URL or reporting period")
    missing = (d.kind=="cpi") & (d.period=="2025-11")
    for field in ("headline","core"):
        if not d[field].isna().equals(missing):
            raise ValueError("Unexpected month-on-month availability")
    rows,annual = [],[]
    for x in d.itertuples():
        for col,k in zip(["headline","core"], PAIRS[x.kind]):
            actual = getattr(x,col)
            unit = "thousands" if k=="nfp" else "percent"
            if pd.notna(actual):
                if k=="nfp" and not float(actual).is_integer():
                    raise ValueError("Payrolls should be reported in whole thousands")
                if k!="nfp" and abs(actual-round(actual,1))>1e-9:
                    raise ValueError("Percent scale")
            record = dict(release_date=x.release_date,release_time_et=x.release_time_et,indicator=k,
                          actual=actual,unit=unit,period=x.period,release_id=x.release_id,
                          source_url=x.source_url)
            if pd.notna(actual):
                rows.append(record)
            if x.kind!="empsit":
                annual.append(dict(record,indicator=k+"_yy",actual=getattr(x,col+"_yy")))
    return pd.DataFrame(rows),pd.DataFrame(annual)


def verify(prints,checks):
    key = ["release_date","indicator"]
    matched = prints.merge(checks,on=key,validate="1:1")
    if not (len(matched)==len(prints)==len(checks)) or not matched.actual.eq(matched.verified_value).all():
        raise ValueError("Different figures on the second reading")
    return matched.source_position.value_counts().to_dict()


def main():
    d = pd.read_csv(INPUT)
    prints,annual = build(d,pd.read_csv(CALENDAR))
    checks = verify(prints,pd.read_csv(VALIDATION))
    paths = [CALENDAR,INPUT,VALIDATION]
    for name,frame in [("prints",prints),("annual",annual)]:
        if frame.actual.isna().any() or frame.duplicated(["indicator","release_date"]).any():
            raise ValueError("Invalid first release")
        path = ROOT/f"{name}.csv"
        csv(path,frame)
        paths.append(path)
    common.atomic_json(ROOT/"audit.json",dict(releases=len(d),checks=checks,counts=prints.indicator.value_counts().to_dict(),
                      files={p.as_posix():common.sha256_file(p) for p in paths}))
    print(len(d),"releases",len(prints),"monthly or labor series entries",len(annual),"year-over-year rates")


if __name__=="__main__":
    main()
