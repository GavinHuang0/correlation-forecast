"""Request the Alpaca exchange calendar only. Join the previously cached 2016+ calendar."""
from datetime import date
import json
from pathlib import Path
from scripts import fetch_alpaca_bars as ap

OUT = Path("outputs/forecast_transfer/extension/core")
OLD = Path("data/prices/alpaca/calendar/2016-01-01_2026-06-30.json")
CALENDAR = OUT/"calendar.json"


def calendar():
    start, end = date(2013,1,1), date(2015,12,31)
    cache = ap.calendar_cache_path(OUT, start, end)
    c = None if cache.exists() else ap.AlpacaClient(ap.load_credentials(ap.DEFAULT_ENV_FILE), timeout=30, retries=2)
    _, file, digest = ap.load_or_fetch_market_calendar(c, start=start, end=end, output_dir=OUT,
                                                     api_base="auto", overwrite=False)
    head, tail = [json.loads(f.read_bytes()) for f in (file, OLD)]
    data = head["sessions"]+tail["sessions"]
    if any(sum(r["date"].startswith(str(y)) for r in head["sessions"]) != 252 for y in range(2013,2016)):
        raise ValueError("Unexpected annual session count")
    if len(ap.normalize_market_calendar(data)) != len(data) or len(data) != 3393:
        raise ValueError("Unexpected historical calendar")
    ap.write_json_atomic(CALENDAR,dict(status="complete", source=head["source"], start=head["start"],
        end=tail["end"], session_count=len(data), sessions=data,
        inputs={file.as_posix():digest, OLD.as_posix():ap.sha256_file(OLD)}))
    print(len(data),[r["date"] for r in head["sessions"] if r["close"]!="16:00"])


if __name__=="__main__":
    calendar()
