"""Build release-clock signals and isolated schedule-only sensitivity inputs."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

from scripts import fetch_official_quant_data as source
from scripts.forecast_transfer import OUT, ROOT, common, csv
from scripts.transfer_calibration import cal

DIRECTORY = Path("data/external/official-quant")
MANIFEST = DIRECTORY/"manifest.json"
CALENDAR = DIRECTORY/"macro_release_calendar.csv"
FED = DIRECTORY/"raw/federal_reserve/fomc_current.html"
RESULTS = ROOT/"jumps/calendar"
OUTPUT = OUT/"jumps/calendar.parquet"
FIRST = pd.Timestamp("2022-11-01")
LAST = pd.Timestamp("2026-06-30")
MAJOR = ("cpi","jobs","ppi")
DELAY = 15
ET = "America/New_York"


def classify(rows, notes):
    """Identify monthly releases, keeping secondary BLS releases separate."""
    bls = rows.source.eq("BLS")
    fed = rows.source.eq("Federal Reserve")
    if not (bls | fed | rows.source.eq("BEA")).all():
        raise ValueError("Unexpected calendar source")
    kind = np.select([
        bls & rows.event_name.str.startswith("Consumer Price Index for "),
        bls & rows.event_name.str.startswith("Employment Situation for "),
        bls & rows.event_name.str.startswith("Producer Price Index for "),
        bls, fed & rows.release_date.isin(notes), fed,
    ], ["cpi","jobs","ppi","other","fed","nondecision"],default="bea")
    return pd.Series(kind,index=rows.index)


def archived():
    """Check official source files, parsed dates, release times, and Fed meeting type."""
    manifest = common.load_json(MANIFEST)
    rows = pd.read_csv(CALENDAR,dtype=str)
    item = manifest["outputs"]["macro_release_calendar"]
    if (manifest["status"]!="complete" or common.sha256_file(CALENDAR)!=item["sha256"] or
            len(rows)!=item["rows"] or pd.Timestamp(manifest["end"])!=LAST):
        raise ValueError("Archival calendar mismatch")
    raw = {Path(row["raw_path"]):row["sha256"] for row in manifest["sources"]}
    paths = [DIRECTORY/f"raw/bls/{year}.html" for year in range(2022,2027)]
    bea = DIRECTORY/"raw/bea/release_dates.json"
    for path in [*paths, FED, bea]:
        if common.sha256_file(path) != raw[path]:
            raise ValueError(f"Source hash mismatch for {path}")
    checks = []
    for path in paths:
        data = path.read_bytes()
        parser = source.TableParser()
        parser.feed(data.decode("utf-8", errors="replace"))
        expected = sum(len(row) >= 3 and row[2].startswith(source.SELECTED_BLS_RELEASES)
                       for row in parser.rows)
        parsed = source.parse_bls_calendar(data,int(path.stem))
        if len(parsed) != expected:
            raise ValueError(f"Unparsed BLS entries in {path}")
        checks += parsed
    checks += source.parse_fomc_headings(FED.read_bytes(),None)
    checks += source.parse_bea_json(bea.read_bytes())
    def clean(df):
        use = df.release_date.between("2022-10-01", str(LAST.date()))
        return df[use].sort_values(["release_date","event_name","release_time_et"]).reset_index(drop=True)
    frame = clean(rows)
    pd.testing.assert_frame_equal(frame,clean(pd.DataFrame(checks))[frame.columns])
    frame["release_date"] = pd.to_datetime(frame.release_date)
    frame["release_et"] = pd.to_datetime(
        frame.release_date.dt.strftime("%Y-%m-%d")+" "+frame.release_time_et).dt.tz_localize(ET)
    if frame.duplicated(["release_date","event_name","source"]).any() or not (
            frame.before_09_cutoff.eq("true")==frame.release_et.dt.hour.lt(9)).all():
        raise ValueError("Conflicting releases or times")
    html = FED.read_text(encoding="utf-8")
    notes = pd.to_datetime(re.findall(r'monetary(\d{8})a1\.htm">Implementation Note',html),format="%Y%m%d")
    frame["kind"] = classify(frame, notes)
    rejected = frame.loc[frame.kind.eq("nondecision"),"release_date"]
    if (list(rejected)!=[pd.Timestamp("2025-08-22")] or "22 (notation vote)" not in html or
            "monetary20250822a.htm" not in html):
        raise ValueError("Check Fed decisions against notation votes")
    if not frame[frame.kind.isin(MAJOR)].release_time_et.eq("08:30").all():
        raise ValueError("Check a major BLS release clock")
    paths += [bea,FED,cal.CAL,CALENDAR,MANIFEST]
    return frame, {p.as_posix():common.sha256_file(p) for p in paths}


def assign(frame, sessions):
    """First strict cutoff after the scheduled time plus buffer, including holidays."""
    if sessions.has_duplicates or not sessions.is_monotonic_increasing or sessions.tz is not None:
        raise ValueError("Expected unique ordered session dates")
    dates = sessions.tz_localize(ET)
    cutoffs = dates + pd.Timedelta(hours=9)
    y = frame.copy()
    if y.release_et.isna().any() or str(y.release_et.dt.tz)!=ET:
        raise ValueError("Release must be timed in New York")
    y["eligible_et"] = y.release_et + pd.Timedelta(minutes=DELAY)
    loc = cutoffs.searchsorted(y.eligible_et,side="right")
    lag = dates.searchsorted(y.eligible_et,side="right")
    y["first_origin"] = sessions.append(pd.DatetimeIndex([pd.NaT]))[loc]
    y["lag_origin"] = sessions.append(pd.DatetimeIndex([pd.NaT]))[lag]
    due = loc < len(sessions)
    if (loc > lag).any() or not (cutoffs[loc[due]] > y.eligible_et[due]).all():
        raise ValueError("Release was used prematurely")
    return y


def build(frame,sessions):
    y = assign(frame,sessions)
    out = pd.DataFrame({"forecast_date":sessions})
    def flag(mask, field):
        return out.forecast_date.isin(y.loc[mask,field]).astype(int)
    major, fed = y.kind.isin(MAJOR), y.kind.eq("fed")
    for k in (*MAJOR,"other"):
        out["cal_"+k] = flag(y.kind.eq(k),"first_origin")
    out["cal_major"] = flag(major,"first_origin")
    out["cal_fed_prev"] = flag(fed,"first_origin")
    out["cal_recent"] = (out[["cal_major","cal_fed_prev"]].max(axis=1)
                         .shift(1,fill_value=0).rolling(3,min_periods=1).sum().astype(int))
    out["lag_major"] = flag(major,"lag_origin")
    out["lag_fed"] = flag(fed,"lag_origin")
    today = y.release_date.eq(y.first_origin) & y.release_time_et.eq("08:30")
    out["release_major_today"] = flag(today & major,"first_origin")
    out["release_bls_today"] = flag(today & y.source.eq("BLS"),"first_origin")
    # Retrospective date flags below are isolated from the release-clock variants.
    out["sched_fed"] = flag(fed,"release_date")
    out["sched_late"] = flag(y.source.eq("BLS") & y.release_time_et.ge("09:00"),"release_date")
    for name, mask in (("major",major),("fed",fed)):
        # Include holidays between the origin and the fifth session, but never the origin itself.
        events = pd.DatetimeIndex(y.release_date[mask]).sort_values()
        left = events.searchsorted(sessions,side="right")
        ends = sessions[np.minimum(np.arange(len(sessions))+4,len(sessions)-1)]
        right = events.searchsorted(ends,side="right")
        out["sched_"+name+"_next4"] = (right>left).astype(int)
    out["sched_complete5"] = (np.arange(len(out))+4 < len(out)).astype(int)
    return out,y


def monthly_coverage(ledger):
    """Audit report reference months, including missing standalone releases."""
    reports = ledger[ledger.kind.isin(MAJOR)].copy()
    months = reports.event_name.str.split(" for ").str[-1]
    reports["reference_month"] = pd.to_datetime(months,format="%B %Y").dt.to_period("M")
    dates = reports.pivot(index="reference_month",columns="kind",values="release_date")
    reference = pd.period_range(FIRST.to_period("M")-1,LAST.to_period("M")-1,freq="M")
    dates = dates.reindex(reference,columns=MAJOR)
    if list(dates.index[dates.isna().any(axis=1)])!=[pd.Period("2025-10")] or len(reports)!=129:
        raise ValueError("Unexpected monthly release coverage")
    return dates.rename_axis("reference_month").reset_index()


def main():
    frame, inputs = archived()
    sessions = cal.sessions()
    if sessions[-1] != LAST:
        raise ValueError("Unsupported study endpoint")
    daily, ledger = build(frame,sessions)
    keep = daily.forecast_date.between(FIRST,LAST)
    daily = daily[keep].reset_index(drop=True)
    if (len(daily)!=917 or daily.isna().any().any() or
            daily.forecast_date.duplicated().any() or not daily.lag_fed.equals(daily.cal_fed_prev)):
        raise ValueError("Inconsistent release coverage")
    ledger = ledger[ledger.release_date.ge(FIRST)]
    monthly = monthly_coverage(ledger)
    common.atomic_parquet(OUTPUT,daily)
    csv(RESULTS/"ledger.csv",ledger)
    csv(RESULTS/"monthly.csv",monthly)
    csv(RESULTS/"coverage.csv",daily.groupby(daily.forecast_date.dt.year.rename("year"))
        .sum(numeric_only=True).reset_index())
    note = dict(inputs=inputs, output=common.sha256_file(OUTPUT), sessions=len(daily),
                first=str(daily.forecast_date.min().date()), last=str(daily.forecast_date.max().date()),
                release_delay_minutes=DELAY, excluded=["bea","nondecision"],
                schedule_only=[c for c in daily if c.startswith("sched_")])
    common.atomic_json(RESULTS/"audit.json",note)
    print(daily.groupby(daily.forecast_date.dt.year).sum(numeric_only=True).T.to_string())


if __name__=="__main__":
    main()
