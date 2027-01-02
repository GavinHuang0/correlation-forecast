"""Reconcile historical earnings with item 2.02 filings. No schedule is implied."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/external/earnings_calendar")
RESULTS = Path("experiments/earnings_calendar")
CAL = Path("data/prices/alpaca/calendar/2016-01-01_2026-06-30.json")
FILINGS = DATA / "edgar/quant500.csv"
START, END = "2016-01-01", "2026-06-30"
ET = "America/New_York"


def stocks():
    return sorted(stock for sec in json.loads(Path("config/price_universe.json").read_bytes())["sectors"]
                  for stock in sec["stocks"])


def sessions():
    return pd.DatetimeIndex([x["date"] for x in json.loads(CAL.read_bytes())["sessions"]])


def raw_calendar():
    rows = []
    for stock in stocks():
        paths = [d / "raw" / f"{stock}.json"
                 for d in [DATA.parent / "alpha-vantage-earnings", DATA / "alpha_supplement"]]
        path = next(p for p in paths if p.exists())
        payload = path.read_bytes()
        manifest = json.loads(path.with_suffix(".manifest.json").read_bytes())
        if hashlib.sha256(payload).hexdigest() != manifest["raw_sha256"]:
            raise ValueError(f"Unverified source for {stock}")
        data = json.loads(payload)
        if data["symbol"] != stock:
            raise ValueError(stock)
        for row in data["quarterlyEarnings"]:
            if START <= row["reportedDate"] <= END:
                rows.append(dict(stock=stock, fiscal_end=row["fiscalDateEnding"],
                                 raw_date=row["reportedDate"], raw_session=row["reportTime"]))
    return pd.DataFrame(rows)


def read_filings():
    filings = pd.read_csv(FILINGS, comment="#", dtype=str)
    filings = filings.loc[filings.ticker.isin(stocks()) & filings.rule.eq("2.02")].copy()
    filings["accepted_et"] = pd.to_datetime(filings.accepted_raw, utc=True).dt.tz_convert(ET)
    filings["accepted_date"] = filings.accepted_et.dt.strftime("%Y-%m-%d")
    filings = filings.loc[filings.accepted_date.between(START, END)]
    if not (filings.time_convention.eq("utc").all() and
            filings.accepted_et.dt.strftime("%H:%M").eq(filings.time_et).all()):
        raise ValueError("Investigate archive clock convention")
    return filings.sort_values(["accepted_et", "accession"])


def reconcile(raw, reviews, filings, calendar):
    keys = ["stock", "raw_date"]
    if not pd.MultiIndex.from_frame(reviews[keys]).isin(pd.MultiIndex.from_frame(raw[keys])).all():
        raise ValueError("A reviewed record changed in the source")
    events = raw.merge(reviews, on=keys, how="left", validate="1:1")
    events["session"] = events.session.fillna(events.raw_session)
    events["reported_date"] = events.reported_date.fillna(events.raw_date)
    if not events.session.isin(["pre-market", "post-market"]).all():
        raise ValueError("Unresolved timing")
    dates = pd.DatetimeIndex(events.reported_date)
    indices = np.where(events.session.eq("post-market"), calendar.searchsorted(dates, side="right"),
                       calendar.searchsorted(dates))
    events["reaction_date"] = calendar[indices].strftime("%Y-%m-%d")
    sec = filings.drop_duplicates(["ticker", "accepted_date"]).rename(
        columns={"ticker": "stock", "accepted_date": "reported_date", "session": "filing_session"})
    events = events.merge(sec[["stock", "reported_date", "accepted_et", "filing_session", "sec_url"]],
                          how="left", on=["stock", "reported_date"], validate="1:1")
    events.loc[events.evidence.eq("EDGAR"), "evidence"] = events.sec_url
    return events.sort_values(["stock", "reported_date"]).reset_index(drop=True)


def publication_clocks(events, wires, extra):
    """Add actual publication clocks only. Neither an SEC clock nor a call is a release."""
    keys = ["stock", "reported_date"]
    listed = events.loc[events.wire_time_et.notna(), keys + ["wire_time_et", "evidence"]]
    listed = listed.rename(columns={"evidence": "source_url"}).assign(source_type="wire")
    published = pd.to_datetime(wires.released_at_utc, utc=True).dt.tz_convert(ET)
    if not published.dt.strftime("%Y-%m-%d").eq(wires.release_date).all():
        raise ValueError("Wire publication date mismatch")
    local = wires.rename(columns={"release_date": "reported_date"}).assign(
        wire_time_et=published.dt.strftime("%H:%M"), source_type="wire")
    clocks = pd.concat([listed, local, *extra], ignore_index=True)
    clocks = clocks.loc[clocks.wire_time_et.notna()]
    if (clocks.groupby(keys).wire_time_et.nunique().gt(1).any() or
            not clocks.wire_time_et.str.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d").all() or
            not clocks.source_url.str.startswith("https://").all()):
        raise ValueError("Conflicting or malformed source times")
    clocks = clocks.drop_duplicates(keys)[keys + ["wire_time_et", "source_url", "source_type"]]
    clocks = clocks.rename(columns={"source_url": "publication_url", "source_type": "publication_source"})
    events = events.drop(columns="wire_time_et").merge(clocks, on=keys, how="left", validate="1:1")
    known = events.loc[events.wire_time_et.notna()]
    if len(known) != len(clocks) or not (
        (known.session.eq("pre-market") & known.wire_time_et.lt("09:30")) |
        (known.session.eq("post-market") & known.wire_time_et.ge("16:00"))
    ).all():
        raise ValueError("Source mismatch with report date/session")
    return events


def coverage(events):
    flags = events.assign(
        pre_market=events.session.eq("pre-market"), post_market=events.session.eq("post-market"),
        date_edits=events.reported_date.ne(events.raw_date), session_edits=events.session.ne(events.raw_session),
        same_day_sec=events.sec_url.notna(), published_minute=events.wire_time_et.notna(),
        sec_during_session=events.filing_session.eq("during_session"))
    summary = flags.groupby("stock")[["pre_market", "post_market", "date_edits", "session_edits",
                                      "same_day_sec", "sec_during_session", "published_minute"]].sum()
    summary.insert(0, "reports", flags.groupby("stock").size())
    summary.to_csv(RESULTS / "coverage.csv", lineterminator="\n")
    print(summary.sum())
    minutes = events.loc[events.wire_time_et.notna()].copy()
    minutes["published"] = pd.to_datetime(
        minutes.reported_date + " " + minutes.wire_time_et
    ).dt.tz_localize(ET)
    minutes["delay"] = (minutes.accepted_et - minutes.published).dt.total_seconds() / 60
    minutes["cutoff"] = (pd.to_datetime(minutes.reaction_date) + pd.Timedelta(hours=9)).dt.tz_localize(ET)
    timings = []
    for sample, group in [("all", minutes), ("2024_on", minutes[minutes.reported_date.ge("2024-01-01")])]:
        for kind, data in [("all", group), *list(group.groupby("publication_source"))]:
            lag = data.delay.dropna()
            timings.append(dict(
                sample=sample, source=kind, observations=len(data), stocks=data.stock.nunique(),
                before_0900=(data.published < data.cutoff).sum(),
                before_0830=(data.published < data.cutoff - pd.Timedelta(minutes=30)).sum(),
                paired=len(lag), filing_earlier_minute=(lag < 0).sum(),
                filing_30m_later=(lag >= 30).sum(), median_sec_minus_publication_min=lag.median(),
                p90_sec_minus_publication_min=lag.quantile(0.9)))
    pd.DataFrame(timings).to_csv(RESULTS / "clocks.csv", index=False, float_format="%.3f", lineterminator="\n")


def main():
    events = reconcile(raw_calendar(), pd.read_csv(RESULTS / "reviewed.csv", dtype=str),
                       read_filings(), sessions())
    if len(events) != 1260 or not events.groupby("stock").size().eq(42).all() or events.duplicated(
            ["stock", "fiscal_end"]).any():
        raise ValueError("Unexpected quarterly coverage")
    unmatched = pd.read_csv(RESULTS / "unmatched.csv", dtype=str)
    keys = ["stock", "reported_date", "session"]
    if set(map(tuple, events.loc[events.sec_url.isna(), keys].to_numpy())) != set(
            map(tuple, unmatched[keys].to_numpy())):
        raise ValueError("Review coverage for days without an SEC match")
    events = events.merge(unmatched[keys + ["source_url"]].rename(columns={"source_url": "alternate_url"}),
                          on=keys, how="left", validate="1:1")
    extra = [unmatched.assign(source_type="wire"),
             pd.read_csv(RESULTS / "wire_minutes.csv", dtype=str).assign(source_type="wire"),
             pd.read_csv(RESULTS / "flashes/issuer_minutes.csv", dtype=str),
             pd.read_csv(RESULTS / "publication_minutes.csv", dtype=str)]
    events = publication_clocks(events, pd.read_csv(DATA / "notices/releases.csv", dtype=str), extra)
    order = ["stock", "fiscal_end", "reported_date", "session", "reaction_date", "wire_time_et",
             "publication_source", "publication_url", "accepted_et", "filing_session", "sec_url",
             "raw_date", "raw_session", "evidence", "alternate_url"]
    events = events[order]
    events.rename(columns={"wire_time_et": "publication_time_et"}).to_csv(
        DATA / "events.csv", index=False, lineterminator="\n")
    print(pd.crosstab(events.session, events.filing_session.fillna("unmatched")))
    coverage(events)
    paths = [CAL, FILINGS, RESULTS / "reviewed.csv", RESULTS / "unmatched.csv",
             DATA / "notices/releases.csv", RESULTS / "wire_minutes.csv",
             RESULTS / "flashes/issuer_minutes.csv", RESULTS / "publication_minutes.csv", DATA / "events.csv"]
    inputs = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for stock in stocks():
        for path in (DATA.parent / "alpha-vantage-earnings", DATA / "alpha_supplement"):
            source = path / "raw" / f"{stock}.json"
            if source.exists():
                inputs[source.as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
                break
    (RESULTS / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
