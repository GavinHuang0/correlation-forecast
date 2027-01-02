"""Build a release schedule from a reviewed set of dated issuer notices."""
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from html import unescape
from zoneinfo import ZoneInfo

from scripts.earnings_ir_download import DATA, REPORT, cache_path

START = date(2016, 1, 1)
END = date(2026, 6, 30)
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
STAMP = re.compile(rf"\b({MONTH}) (\d{{1,2}})\s*,\s*(20\d\d)\b", re.I)
WEEK = re.compile(rf"\b(Monday|Tuesday|Wednesday|Thursday|Friday),?\s+({MONTH}) (\d{{1,2}})\b(?:,\s*(20\d\d))?", re.I)
TIME = r"(\d{1,2})(?::(\d\d))?\s*([ap])\.?m\.?"


def clean(html):
    text = re.sub(r"(?is)<(script|style|noscript|svg)\b[^>]*>.*?</\1>", " ", html)
    text = " ".join(unescape(re.sub(r"<[^>]+>", " ", text)).split())
    h1 = re.search(r"<h1\b[^>]*>(.*?)</h1>", html, flags=re.S | re.I)
    if h1:
        title = " ".join(unescape(re.sub(r"<[^>]+>", " ", h1[1])).split())
        if title and title in text:
            text = text[text.rindex(title):]
    return text


def parse_date(month, day, year):
    return datetime.strptime(f"{month[:3]} {day} {year}", "%b %d %Y").date()


def clock(text, pattern, add_hours=0):
    match = re.search(pattern + TIME, text, re.I)
    if not match:
        return ""
    hh, mm, suffix = match.groups()[-3:]
    hour = int(hh) % 12 + 12 * (suffix.lower() == "p") + add_hours
    return f"{hour:02d}:{mm or '00'}"


def weekday_dates(text, notice):
    for hit in WEEK.finditer(text):
        day, month, number, year = hit.groups()
        scheduled = parse_date(month, number, year or notice.year)
        if scheduled.strftime("%A").lower() != day.lower():
            raise ValueError(f"Weekday does not match {hit[0]}")
        if scheduled > notice:
            yield scheduled, text[hit.end():]


def parse(ticker, text):
    """Yield notice, report date, approximate release clock, session and call clock."""
    stamps = [parse_date(*hit.groups()) for hit in STAMP.finditer(text)]
    if ticker in {"GS", "C", "MS", "JPM", "WFC"}:
        if ticker == "WFC":
            notice = datetime.strptime(re.search(r"\d\d/\d\d/20\d\d", text)[0], "%m/%d/%Y").date()
            if notice.year == 2018:
                for scheduled in stamps[:4]:
                    yield notice, scheduled, "", "unknown", ""
                return
        else:
            notice = stamps[0]
        release = clock(text, r"(?:announced|released|press release|issued) at approximately ")
        default_call = clock(text, r"(?:call will be at |will be held at |teleconference at approximately )")
        for scheduled, suffix in weekday_dates(text, notice):
            call = clock(suffix, r"^,?\s*at ") or default_call
            if ticker == "C" and notice == date(2023, 9, 15):
                call = "12:00" if scheduled == date(2024, 1, 12) else "11:00"
            if ticker == "MS" and suffix.startswith(", at approximately"):
                release = clock(suffix, r"^, at approximately ")
                call = clock(suffix, r"call .{0,120}? at ")
            yield notice, scheduled, release, "BMO" if release and release < "09:30" else "unknown", call
    elif ticker in {"AMD", "NVDA", "CAT"}:
        notice = stamps[0]
        if ticker == "CAT":
            text = text.split("will release ", 1)[1]
        scheduled, suffix = next(weekday_dates(text, notice))
        if ticker == "AMD" and re.search("after the (close of market|market close)", text, re.I):
            yield notice, scheduled, "", "AMC", clock(suffix, "results at ")
        if ticker == "NVDA" and re.search(r"publicly announced at approximately 1:20 p.m. PT", text):
            yield notice, scheduled, "16:20", "AMC", clock(suffix, "^,? at ", 3)
        if ticker == "CAT" and re.search(r"at 5:30 a.m. C[SD]?T", text):
            call = "08:30" if re.search(r"7:30 a.m. C[SD]?T", text) else ""
            yield notice, scheduled, "06:30", "BMO", call
    elif ticker == "GILD" and "after the market closes" in text:
        scheduled, notice = stamps[:2]
        yield notice, scheduled, "", "AMC", clock(text, "market closes. At ")
    elif ticker == "MU" and re.search("Micron (?:Technology )?to Report", text):
        scheduled, notice = stamps[:2]
        call = clock(text, "at ", 2) if re.search("Mountain time", text, re.I) else ""
        yield notice, scheduled, "", "unknown", call
    elif ticker == "BA" and "will release its financial results" in text:
        notice = stamps[0]
        scheduled, suffix = next(weekday_dates(text, notice))
        yield notice, scheduled, "", "unknown", clock(suffix, "that day at ")


def make_row(ticker, url, sha, notice, scheduled, release, session, call, method="issuer_html"):
    if not START <= scheduled <= END or not notice < scheduled or scheduled.weekday() > 4:
        raise ValueError(f"Invalid notice timing {ticker} {notice} {scheduled}")
    available = datetime.combine(notice + timedelta(days=1), datetime.min.time(), ZoneInfo("America/New_York"))
    return {
        "ticker": ticker, "notice_date": notice.isoformat(),
        "available_at_utc": available.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scheduled_date": scheduled.isoformat(), "release_time_et": release, "release_session": session,
        "call_time_et": call, "source_url": url, "source_sha256": sha, "source_type": method,
        "release_calendar_quarter": f"{scheduled.year}Q{(scheduled.month-1)//3+1}",
    }


def main():
    rows, rejected = [], []
    pages = json.loads((REPORT / "urls.json").read_text(encoding="utf-8"))
    for ticker, urls in pages.items():
        for url in urls:
            path = cache_path(ticker, url)
            if not path.exists():
                rejected.append((ticker, url, "not_downloaded"))
                continue
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["sha256"]:
                raise ValueError(f"Invalid cached notice {path}")
            text = clean(raw.decode("utf-8", errors="replace"))
            records = list(parse(ticker, text))
            if not records:
                rejected.append((ticker, url, "no_release_schedule"))
            for values in records:
                if START <= values[1] <= END:
                    rows.append(make_row(ticker, url, digest, *values))
    with (REPORT / "reviewed.csv").open(encoding="utf-8") as src:
        for entry in csv.DictReader(src):
            for scheduled, call in zip(entry["dates"].split(), entry["calls"].split(), strict=True):
                rows.append(make_row(entry["ticker"], entry["url"], "", date.fromisoformat(entry["notice"]),
                                     date.fromisoformat(scheduled), entry["release"], entry["session"],
                                     call, method="reviewed_issuer_notice"))
    rows.sort(key=lambda row: (row["ticker"], row["notice_date"], row["scheduled_date"]))
    if rejected:
        raise ValueError(f"{len(rejected)} missing/unrecognized pages. Retaining any previous calendar.")
    unique_keys = {(r["ticker"], r["release_calendar_quarter"], r["notice_date"]) for r in rows}
    if len(unique_keys) != len(rows):
        raise ValueError("Duplicate notice vintage")
    # Freeze the reviewed facts so that later edits to issuer pages are visible.
    keys = ["ticker", "notice_date", "scheduled_date", "release_time_et", "release_session", "call_time_et"]
    summary = [{k: r[k] for k in keys} for r in rows]
    with (REPORT / "schedule.csv").open(encoding="utf-8") as src:
        if list(csv.DictReader(src)) != summary:
            raise ValueError("Schedule differs from the reviewed snapshot")
    with (DATA / "notices.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(Counter(row["ticker"] for row in rows))


if __name__ == "__main__":
    main()
