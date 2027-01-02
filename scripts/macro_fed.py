"""FOMC surprises in basis points from SF Fed monetary-event and statement windows."""
from __future__ import annotations

import json
import re
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts.forecast_transfer import ROOT, OUT, common, csv

DATA=OUT/"macro/fed"
REPORT=ROOT/"macro/fed"
SOURCE="https://www.frbsf.org/wp-content/uploads/USMPD.xlsx"
PAGE="https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/"
FILE=DATA/"USMPD.xlsx"
CALENDAR=OUT/"extension/core/calendar.json"
EVENTS=ROOT/"jumps/calendar/ledger.csv"
LAST="2026-06-30"
ED=["ED1","ED2","ED3","ED4"]
COLUMNS=["Date","date_time","Unscheduled","PC","MP1","MP2",*ED]


def table(workbook, name):
    """Read numeric data from an Open XML workbook with inline column names."""
    sheets=ET.fromstring(workbook.read("xl/workbook.xml")).findall(".//{*}sheet")
    sheet={s.get("name"):s.get("sheetId") for s in sheets}[name]
    rows=ET.fromstring(workbook.read(f"xl/worksheets/sheet{sheet}.xml")).findall(".//{*}row")
    def key(cell):
        return re.sub(r"[0-9]+$","",cell.get("r"))
    names={key(c):c.findtext(".//{*}t") for c in rows[0]}
    records=[]
    for row in rows[1:]:
        record={names.get(key(c)):float(c.findtext("{*}v")) for c in row
                if names.get(key(c)) in COLUMNS and c.findtext("{*}v") is not None}
        if record:
            records.append(record)
    df=pd.DataFrame(records)
    for col in ("Date","date_time"):
        df[col]=pd.to_datetime(df[col],unit="D",origin="1899-12-30").dt.round("s")
    df=df.loc[df.Date.between("2013-01-01",LAST)].set_index("Date").sort_index()
    if not df.index.is_unique or not (df.date_time.dt.normalize()==df.index).all():
        raise ValueError("Invalid event dates")
    return df


def basis_points(df):
    if not np.isfinite(df[ED].to_numpy()).all():
        raise ValueError("Incomplete futures curve")
    return 100*df[ED].mean(axis=1)


def eligibility(times, sessions):
    """First equity forecast at 09:00 ET strictly after the observed event and a 15 minute buffer."""
    ends=pd.DatetimeIndex(times)+pd.Timedelta(minutes=15)
    first=sessions.searchsorted(ends-pd.Timedelta(hours=9),side="right")
    if (first>=len(sessions)).any():
        raise ValueError("Insufficient calendar")
    return sessions[first]


def construct():
    with ZipFile(FILE) as f:
        stmt,press,events=(table(f,n) for n in ("Statements","Press Conferences","Monetary Events"))
    scheduled=events.loc[events.Unscheduled.eq(0)].copy()
    stmt=stmt.loc[scheduled.index]
    press=press.loc[scheduled.index[scheduled.PC.eq(1)]]
    if not (stmt.Unscheduled.eq(0).all() and stmt.date_time.equals(scheduled.date_time)):
        raise ValueError("Unmatched statements")
    if not (stmt.date_time.dt.hour.ge(14).all() and
            press.date_time.dt.strftime("%H:%M").eq("14:30").all()):
        raise ValueError("Unexpected event time")
    d=pd.DataFrame(index=scheduled.index)
    d["release_et"]=stmt.date_time
    d["window_end_et"]=stmt.date_time+pd.Timedelta(minutes=20)
    d.loc[press.index,"window_end_et"]=press.date_time+pd.Timedelta(minutes=60)
    sessions=pd.DatetimeIndex([e["date"] for e in json.loads(CALENDAR.read_bytes())["sessions"]])
    d["forecast_date"]=eligibility(d.window_end_et,sessions)
    if d.forecast_date.duplicated().any() or (d.forecast_date<=d.index).any():
        raise ValueError("Forecast eligibility mismatch")
    d["mp1_bp"]=100*stmt.MP1
    d["mp2_bp"]=100*stmt.MP2
    d["path_bp"]=basis_points(scheduled)
    d["statement_bp"]=basis_points(stmt)
    d["press_bp"]=basis_points(press)
    d["press_conference"]=scheduled.PC.astype(int)
    d["contract"]=np.where(d.index.year>=2022,"SOFR","Eurodollar")
    for col in ED:
        d[col.lower()+"_bp"]=100*scheduled[col]
    if d.drop(columns="press_bp").isna().any().any():
        raise ValueError("Incomplete scheduled meetings")
    d["source"]=SOURCE
    d=d.rename_axis("release_date").reset_index()
    recent=d.loc[d.release_date.ge("2022-11-01")].reset_index(drop=True)
    ledger=pd.read_csv(EVENTS,parse_dates=["release_date","first_origin"])
    expected=ledger.loc[ledger.kind.eq("fed"),["release_date","first_origin"]].reset_index(drop=True)
    if len(recent)!=30 or not np.array_equal(recent[["release_date","forecast_date"]].values,expected.values):
        raise ValueError("Meeting coverage differs from existing Federal Reserve dates")
    np.testing.assert_allclose(recent.statement_bp+recent.press_bp,recent.path_bp,atol=1e-8,rtol=0)
    if not recent.release_et.dt.strftime("%H:%M").eq("14:00").all():
        raise ValueError("Statement time mismatch")
    return d, len(events)-len(d)


def main():
    if not FILE.exists():
        DATA.mkdir(exist_ok=True,parents=True)
        with urlopen(SOURCE,timeout=30) as response:
            body=response.read()
        if body[:2]!=b"PK":
            raise ValueError("Workbook unavailable")
        FILE.write_bytes(body)
    d,excluded=construct()
    dest=REPORT/"ledger.csv"
    csv(dest,d)
    paths=[FILE,CALENDAR,EVENTS,dest]
    recent=d[d.release_date.ge("2022-11-01")]
    common.atomic_json(REPORT/"audit.json",dict(source=SOURCE,page=PAGE,first=d.release_date.min().date().isoformat(),
        last=d.release_date.max().date().isoformat(),scheduled=len(d),unscheduled_excluded=excluded,
        recent=len(recent),matched=len(recent),study=int(d.forecast_date.ge("2024-07-01").sum()),
        files={p.as_posix():common.sha256_file(p) for p in paths}))
    print(len(d),len(recent),recent[["mp1_bp","path_bp","statement_bp"]].agg(["mean","min","max","std"]))


if __name__=="__main__":
    main()
