"""Check 1F source availability without accounts, private API keys or models."""
import csv
import html
import json
import math
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


OUT = Path("experiments/forecast_transfer/adaptation/sources")
GROUPS = json.loads(Path("config/price_expansion.json").read_bytes())["sectors"]
UNIVERSE = [(g["name"], t) for g in GROUPS for t in [*g["stocks"], g["benchmark"]]]
UNIVERSE += [("Market", "SPY"), ("Historical alias", "MWD"), ("Historical alias", "IGW")]
CATALOG = "https://stockdataarchive.com/stocks/{}/"
DUKAS = "https://raw.githubusercontent.com/azataiot/dukascopy-tools/master/README.md"
DEMO = ("https://www.alphavantage.co/query?function=TIME_SERIES_INTRADAY"
        "&symbol={}&interval=5min&month=2009-01&outputsize=full&apikey=demo")


def get(url):
    with urllib.request.urlopen(url, timeout=25) as response:
        raw = response.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("Unexpected payload size")
    return raw.decode("utf-8")


def save(name, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def catalog(item):
    sector, ticker = item
    url = CATALOG.format(ticker.lower())
    result = dict(sector=sector, ticker=ticker, url=url)
    try:
        contents = " ".join(html.unescape(re.sub("<[^>]*>", " ", get(url))).split())
        first = re.search(r"First day (\d{4}-\d\d-\d\d)", contents)
        result["first_day"] = first.group(1) if first else ""
        block = contents.partition("Year Trading days on file Trades ")[2]
        periods = re.findall(r"\b(20(?:0[5-9]|1[0-5])) (\d{1,3}) ([0-9,]+)\b", block)
        if not first or (not periods and result["first_day"] < "2016"):
            result["status"] = "unrecognized page"
            return result
        for year, days, trades in periods:
            result["days_" + year] = int(days)
            result["trades_" + year] = int(trades.replace(",", ""))
        result["status"] = "listed" if periods else "starts 2016 or later"
    except (OSError, ValueError) as exc:
        result["status"] = str(exc)
    return result


def alpha(ticker):
    url = DEMO.format(ticker)
    payload = json.loads(get(url))
    rows = payload.get("Time Series (5min)", {})
    result = dict(ticker=ticker, url=url, rows=len(rows))
    if not rows:
        result["status"] = "no data returned" if "Information" in payload else "unrecognized response"
        return result
    meta = payload["Meta Data"]
    if (meta["2. Symbol"] != ticker or meta["4. Interval"] != "5min"
            or meta["6. Time Zone"] != "US/Eastern"):
        raise ValueError("Unexpected feed")
    slots = defaultdict(set)
    for ts, bar in rows.items():
        if not ts.startswith("2009-01-"):
            raise ValueError("Wrong month")
        minute = int(ts[11:13])*60 + int(ts[14:16]) - 570
        if 0 <= minute < 390:
            price = float(bar["4. close"])
            if minute % 5 or not math.isfinite(price) or price <= 0:
                raise ValueError("Invalid close or timestamp")
            slots[ts[:10]].add(minute)
    result.update(status="ok", regular_days=len(slots),
                  full_5m_days=sum(len(s) == 78 for s in slots.values()),
                  full_15m_days=sum(len({m // 15 for m in s}) == 26 for s in slots.values()))
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        catalog_rows = list(pool.map(catalog, UNIVERSE))
    save("vendor_coverage.csv", catalog_rows)
    print("Vendor catalogue entries with some pre-2016 data",
          sum(row["status"] == "listed" for row in catalog_rows))
    demo = [alpha(t) for t in ("IBM", "JPM", "XLF")]
    save("alpha_demo.csv", demo)
    print("Alpha Vantage", [(d["ticker"], d["rows"]) for d in demo])
    result = []
    lines = get(DUKAS).splitlines()
    for sector, ticker in UNIVERSE:
        key = "`" + ticker.lower() + "ususd`"
        cells = next((r.split("|") for r in lines if "|" + key + "|" in r), [])
        result.append(dict(sector=sector, ticker=ticker, earliest_minute=cells[4] if cells else "unlisted"))
    save("dukascopy_catalogue.csv", result)
    print("Dukascopy historical catalogue entries", sum(x["earliest_minute"] != "unlisted" for x in result))


if __name__ == "__main__":
    main()
