"""Recover issuer notices and actual results wires independently from cached Massive news."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from scripts.quant_deterministic_news_training_v4 import common

ROOT = Path("data/raw/massive/ordinary_news")
ARCHIVES = (ROOT / "free_v1", ROOT / "free_v1_benchmarks")
TARGETS = Path("config/news_target_universe_30.json")
EXTERNAL = Path("data/external")
CALENDAR = EXTERNAL / "earnings_calendar"
ALPHA = (EXTERNAL / "alpha-vantage-earnings/raw", CALENDAR / "alpha_supplement/raw")
LOCAL = CALENDAR / "notices"
PUBLIC = Path("experiments/earnings_calendar/notices")
END = date(2026, 6, 30)
NY = "America/New_York"
# These are the matching issuer templates found after inspecting all wire headlines.
AUTHORS = {
    "AMD": ("advanced micro devices, inc.",),
    "MU": ("micron technology, inc.",),
    "NVDA": ("nvidia corporation", "nvidia"),
    "UPS": ("ups",),
}
FINAL = {
    "AMD": r"AMD Reports (?:First|Second|Third|Fourth) Quarter .*Financial Results",
    "MU": r"Micron Technology, Inc\. Reports Results for the .*Quarter .*Fiscal \d{4}",
    "NVDA": r"NVIDIA Announces Financial Results for .*Quarter .*Fiscal \d{4}",
    "UPS": r"UPS Releases [1-4]Q \d{4} Earnings",
}
DATE = re.compile(
    r"\b(Jan\w*|Feb\w*|Mar\w*|Apr\w*|May|Jun\w*|Jul\w*|Aug\w*|Sep\w*|Oct\w*|Nov\w*|Dec\w*)"
    r"\.?\s+(\d{1,2}),\s*(20\d\d)\b", re.I
)
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def archive() -> dict[str, dict]:
    """Verify local pages, then deduplicate by provider ID before any text matching."""
    result = {}
    for folder in ARCHIVES:
        manifest = common.load_json(folder / "manifest.json")
        if manifest["status"] != "complete":
            raise ValueError("Incomplete Massive news cache")
        for page in manifest["pages"]:
            path = folder / page["path"]
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != page["gzip_sha256"]:
                raise ValueError(f"Page changed: {path}")
            for record in json.loads(gzip.decompress(raw))["results"]:
                if record["published_utc"][:10] <= END.isoformat():
                    result.setdefault(record["id"], record)
    return result


def single_date(text: str) -> date | None:
    dates = {
        date(int(year), MONTHS.index(month[:3].lower()) + 1, int(day))
        for month, day, year in DATE.findall(text)
    }
    return dates.pop() if len(dates) == 1 else None


def parse(record: dict) -> tuple[str, dict] | None:
    """Parse only explicit single-issuer releases. Never read actual dates to form notices."""
    url = record.get("article_url", "")
    if record["publisher"]["name"] != "GlobeNewswire Inc." or urlsplit(url).hostname != "www.globenewswire.com":
        return None
    tickers = record["tickers"]
    if len(tickers) != 1 or tickers[0] not in AUTHORS:
        return None
    stock = tickers[0]
    if (record.get("author") or "").strip().lower() not in AUTHORS[stock]:
        return None
    title = " ".join(record["title"].split())
    desc = " ".join((record.get("description") or "").split())
    timestamp = pd.Timestamp(record["published_utc"]).tz_convert(NY)
    publication = timestamp.date()
    if publication > END:
        return None
    source = {"source_url": url, "article_id": record["id"]}
    if re.fullmatch(FINAL[stock], title, re.I):
        session = "regular"
        if timestamp.hour * 60 + timestamp.minute < 570:
            session = "pre-market"
        elif timestamp.hour >= 16:
            session = "post-market"
        return "releases", {
            "stock": stock, "release_date": publication.isoformat(),
            "released_at_utc": record["published_utc"], "release_session": session, **source,
        }
    session, clock, call = "unknown", "", ""
    if stock == "AMD" and re.fullmatch(r"AMD to Report Fiscal .*Quarter .*Financial Results", title, re.I):
        match = re.search(r"will report .*?financial results on (.*?) after the close of market\b", desc, re.I)
        if not match:
            return None
        day = single_date(match[1])
        session = "post-market"
        if re.search(r"conference call .*?at 5:00 p\.m\. E[SD]?T\b", desc, re.I):
            call = "17:00"
    elif stock == "UPS" and re.fullmatch(r"UPS to release .*quarter .*results on .+", title, re.I):
        match = re.search(r"will announce .*?results on (.*?), at approximately 6:00 a\.m\. Eastern Time", desc, re.I)
        if not match:
            return None
        day = single_date(match[1])
        if day != single_date(title):
            return None
        session, clock = "pre-market", "06:00"
    elif stock == "MU" and re.fullmatch(r"Micron Technology to Report Fiscal .* Quarter Results on .+", title, re.I):
        # The headline supplies the release date. The only clock in the description is the call.
        day = single_date(title)
        if day is not None and "conference call on" in desc:
            after_call = desc.split("conference call on", 1)[1]
            if single_date(after_call) != day:
                return None
            if "2:30 p.m. Mountain time" in after_call:
                call = pd.Timestamp(f"{day} 14:30", tz="America/Denver").tz_convert(NY).strftime("%H:%M")
    else:
        return None
    if day is None or not publication < day <= min(END, publication + timedelta(days=100)):
        return None
    return "advance_notices", {
        "stock": stock, "announced_at_utc": record["published_utc"], "release_date": day.isoformat(),
        "release_session": session, "scheduled_release_time_et": clock,
        "approximate_clock": bool(clock), "call_time_et": call, **source,
    }


def references(universe: list[str]) -> pd.DataFrame:
    """External reported dates are used only to check already-extracted calendar records."""
    rows = []
    for stock in universe:
        path = next((p / f"{stock}.json" for p in ALPHA if (p / f"{stock}.json").exists()), None)
        if path is None:
            continue
        doc = common.load_json(path)
        if doc["symbol"] != stock:
            raise ValueError(f"Unexpected reference symbol in {path}")
        for item in doc["quarterlyEarnings"]:
            day = item["reportedDate"]
            if "2016-01-01" <= day <= END.isoformat():
                rows.append({"stock": stock, "release_date": day, "reported_session": item.get("reportTime")})
    return pd.DataFrame(rows).drop_duplicates()


def validate(frame: pd.DataFrame, alpha: pd.DataFrame) -> dict:
    matched = frame.merge(alpha, on=["stock", "release_date"], how="left", validate="one_to_one", indicator=True)
    availability = matched.stock.isin(alpha.stock)
    exact = matched._merge.eq("both")
    timed = matched.release_session.ne("unknown") & exact
    return {
        "rows": len(frame), "by_stock": frame.stock.value_counts().to_dict(),
        "first_date": frame.release_date.min(), "last_date": frame.release_date.max(),
        "dates_with_reference_stock": int(availability.sum()), "dates_confirmed": int(exact.sum()),
        "session_checks": int(timed.sum()),
        "sessions_confirmed": int((timed & matched.release_session.eq(matched.reported_session)).sum()),
    }


def main() -> None:
    universe = sorted(common.load_json(TARGETS)["targets"])
    records = archive()
    outputs = {"advance_notices": [], "releases": []}
    for record in records.values():
        found = parse(record)
        if found is not None:
            name, row = found
            outputs[name].append(row)
    frames = {}
    for name, rows in outputs.items():
        frame = pd.DataFrame(rows).sort_values(["release_date", "stock"]).reset_index(drop=True)
        if not frame.stock.isin(universe).all() or frame.duplicated(["stock", "release_date"]).any():
            raise ValueError("Check for duplicate or out-of-scope issuer releases")
        common.atomic_text(LOCAL / f"{name}.csv", frame.to_csv(index=False, lineterminator="\n"))
        frames[name] = frame
    alpha = references(universe)
    notices = frames["advance_notices"]
    checked = notices.merge(frames["releases"], on=["stock", "release_date"], validate="one_to_one")
    if not (pd.to_datetime(checked.announced_at_utc, utc=True) < pd.to_datetime(checked.released_at_utc, utc=True)).all():
        raise ValueError("A purported advance notice followed release")
    actual_clock = pd.to_datetime(checked.released_at_utc, utc=True).dt.tz_convert(NY).dt.strftime("%H:%M")
    notice_days = pd.to_datetime(notices.announced_at_utc, utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    leads = (pd.to_datetime(notices.release_date) - notice_days).dt.days
    coverage = []
    for start in ["2016-01-01", "2020-01-01", "2022-11-01", "2024-01-01", "2024-07-01"]:
        window = notices.release_date.ge(start)
        coverage.append({
            "start_inclusive": start, "through": END.isoformat(),
            "alpha_report_dates": int(alpha.release_date.ge(start).sum()),
            "notices": int(window.sum()),
            "notices_with_session": int((window & notices.release_session.ne("unknown")).sum()),
            "result_wires": int(frames["releases"].release_date.ge(start).sum()),
        })
    common.atomic_text(PUBLIC / "coverage.csv", pd.DataFrame(coverage).to_csv(index=False, lineterminator="\n"))
    summary = {
        "universe_size": len(universe),
        "unique_articles": len(records),
        "wire_articles": sum(r["publisher"]["name"] == "GlobeNewswire Inc." for r in records.values()),
        "alpha_reference_stocks": sorted(alpha.stock.unique()),
        "notices_with_release_wire": len(checked),
        "min_lead_days": int(leads.min()), "median_lead_days": float(leads.median()),
        "max_lead_days": int(leads.max()),
        "scheduled_clocks_checkable": int(checked.approximate_clock.sum()),
        "scheduled_clocks_equal_wire_minute": int(actual_clock.eq(checked.scheduled_release_time_et).sum()),
        "notice_sessions": notices.release_session.value_counts().to_dict(),
        "notices_with_approximate_release_clock": int(notices.approximate_clock.sum()),
        "notices_with_call_clock": int(notices.call_time_et.ne("").sum()),
        "manifest_hashes": {str(p.as_posix()): common.sha256_file(p / "manifest.json") for p in ARCHIVES},
        "output_hashes": {name: common.sha256_file(LOCAL / f"{name}.csv") for name in frames},
        **{name: validate(frame, alpha) for name, frame in frames.items()},
    }
    common.atomic_json(PUBLIC / "audit.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
