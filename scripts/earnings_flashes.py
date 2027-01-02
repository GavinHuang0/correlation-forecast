"""Cache report-day headline metadata from Alpaca and identify earnings newsflashes."""

from __future__ import annotations

import argparse
import http.client
import json
import re
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from scripts import earnings_notice_audit as notices
from scripts import fetch_alpaca_bars as alpaca
from scripts.quant_deterministic_news_training_v4 import common

LOCAL = Path("data/external/earnings_calendar/flashes")
PUBLIC = Path("experiments/earnings_calendar/flashes")
HOST = "data.alpaca.markets"
ENDPOINT = "/v1beta1/news"
PROBE = {"2024-04-30", "2024-04-12", "2024-04-25", "2024-04-26"}
FIRST_DAY = "2026-04-29"
KEEP = ("id", "created_at", "updated_at", "source", "headline", "author", "symbols", "url")
ISSUERS = {
    "ABBV": "AbbVie", "AMD": "AMD", "AMGN": "Amgen", "AVGO": "Broadcom", "CAT": "Caterpillar",
    "COP": "ConocoPhillips", "CVX": "Chevron", "DE": "Deere & Company", "EOG": "EOG Resources",
    "GILD": "Gilead Sciences", "MPC": "Marathon Petroleum", "MRK": "Merck", "MU": "Micron Technology",
    "NVDA": "NVIDIA", "PFE": "Pfizer", "QCOM": "Qualcomm", "XOM": "ExxonMobil",
}


class NewsClient:
    """Single fixed HTTPS destination, no redirects, at most 120 requests a minute."""

    def __init__(self):
        self.headers = alpaca.AlpacaClient(alpaca.load_credentials(alpaca.DEFAULT_ENV_FILE)).headers
        self.connection = http.client.HTTPSConnection(HOST, timeout=25)
        self.next_at = 0.0

    def page(self, query: dict) -> dict:
        path = ENDPOINT + "?" + urlencode(query)
        for attempt in range(4):
            time.sleep(max(0.0, self.next_at - time.monotonic()))
            self.next_at = time.monotonic() + 0.51
            try:
                self.connection.request("GET", path, headers=self.headers)
                response = self.connection.getresponse()
                body = response.read()
                if response.status == 200:
                    return json.loads(body)
                if response.status not in (429, 500, 502, 503, 504):
                    raise SystemExit(f"Alpaca news stopped at HTTP {response.status}")
                time.sleep(61 if response.status == 429 else 2 ** attempt)
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as error:
                self.connection.close()
                if attempt == 3 or isinstance(error, (ConnectionRefusedError, PermissionError)):
                    raise SystemExit(f"Alpaca news connection failed: {type(error).__name__}") from None
                time.sleep(2 ** attempt)
        raise SystemExit("Alpaca news failed after retries")

    def fetch(self, day: str, symbols: list[str]) -> dict:
        query = {
            "symbols": ",".join(sorted(symbols)), "sort": "asc", "limit": 50,
            "include_content": "false",
            "start": pd.Timestamp(f"{day} 04:00", tz=notices.NY).isoformat(),
            "end": pd.Timestamp(f"{day} 19:59:59", tz=notices.NY).isoformat(),
        }
        news = {}
        seen = set()
        for _ in range(50):
            response = self.page(query)
            for record in response["news"] or []:
                news[record["id"]] = {field: record.get(field) for field in KEEP}
            token = response.get("next_page_token")
            if not token:
                return {"date": day, "symbols": sorted(symbols), "news": list(news.values())}
            if token in seen:
                raise ValueError("Repeated pagination token")
            seen.add(token)
            query["page_token"] = token
        raise ValueError("Too many articles, day not cached")


def flash(record: dict, day: str) -> dict | None:
    """Conservative feed timestamp, independent of primary-source release clocks."""
    symbols = record["symbols"]
    if len(symbols) != 1 or symbols[0] not in ISSUERS:
        return None
    symbol = symbols[0]
    if not re.match(re.escape(ISSUERS[symbol]) + r" Reports .*(?:Results|Earnings)\b", record["headline"], re.I):
        return None
    # Review of all 38 records found forward-looking links labelled as realized results.
    if re.search("ahead-of-earnings|schedules-|to-announce-|expects-fiscal-", record["url"], re.I):
        return None
    at = max(pd.Timestamp(record[key]) for key in ("created_at", "updated_at")).tz_convert(notices.NY)
    if at.date().isoformat() != day:
        return None
    minute = at.hour * 60 + at.minute
    return {
        "stock": symbol, "reported_date": day, "evidence": "earnings_newsflash",
        "observed_at_et": at.isoformat(), "source": record["source"],
        "observed_session": "pre-market" if minute < 570 else "post-market" if minute >= 960 else "regular",
        "article_id": record["id"], "source_url": record["url"],
    }


def summarize(events: pd.DataFrame, articles: list[dict]) -> None:
    keys = ["stock", "reported_date"]
    references = events.rename(columns={"release_date": "reported_date"})
    minutes = pd.read_csv(PUBLIC / "issuer_minutes.csv")
    if not minutes.source_type.isin(["issuer", "wire"]).all():
        raise ValueError("Issuer/wire evidence required")
    minutes_check = minutes.merge(references, how="left", on=keys, validate="one_to_one")
    if minutes_check.reported_session.isna().any():
        raise ValueError("Unmatched reported date for primary source")
    sessions = minutes_check.wire_time_et.map(lambda clock: "pre-market" if clock < "09:30" else "post-market")
    conflicts = minutes_check[sessions.ne(minutes_check.reported_session)][keys].to_dict("records")
    flashes = pd.DataFrame(articles).sort_values("observed_at_et").drop_duplicates(keys)
    flashes = flashes.merge(references, how="left", on=keys, validate="one_to_one")
    if flashes.reported_session.isna().any():
        raise ValueError("Unmatched flash date")
    flashes["matches_session"] = flashes.observed_session.eq(flashes.reported_session)
    common.atomic_text(LOCAL / "confirmed.csv", minutes.to_csv(index=False, lineterminator="\n"))
    common.atomic_text(LOCAL / "newsflashes.csv", flashes.to_csv(index=False, lineterminator="\n"))
    common.atomic_json(PUBLIC / "coverage.json", {
        "all_reference_reports": len(events),
        "no_feed_before_first_available_day": int((events.release_date < FIRST_DAY).sum()),
        "covered_report_windows": int((events.release_date >= FIRST_DAY).sum()),
        "earliest_supported_newsflash_per_report": len(flashes),
        "flash_session_agreements": int(flashes.matches_session.sum()),
        "primary_source_minutes": len(minutes), "primary_source_session_discrepancies": conflicts,
        "minute_source_counts": minutes.source_type.value_counts().to_dict(),
        "feed_names": sorted(flashes.source.unique()),
    })


def run(mode: str) -> None:
    universe = sorted(common.load_json(notices.TARGETS)["targets"])
    events = notices.references(universe)
    if len(events) != 1260 or events.duplicated(["stock", "release_date"]).any():
        raise ValueError("Historical reference set is incomplete")
    client = None
    observations = []
    full_events = events
    if mode != "probe":
        boundary = LOCAL / "raw" / "history.json"
        if not boundary.exists():
            if mode == "audit":
                raise ValueError("Missing feed history check")
            client = NewsClient()
            # A single unfiltered date-range request covers all earlier report windows.
            query = {"start": "2016-01-01T00:00:00Z", "end": f"{FIRST_DAY}T00:00:00Z",
                     "limit": 1, "sort": "asc", "include_content": "false"}
            response = client.page(query)
            if "news" not in response or response.get("news") or response.get("next_page_token"):
                raise ValueError("Historical news available, expand query interval")
            common.atomic_json(boundary, {"query": query, "observed_articles": 0})
        check = common.load_json(boundary)
        if check["observed_articles"] or check["query"]["end"] != f"{FIRST_DAY}T00:00:00Z":
            raise ValueError("Unexpected history coverage")
        events = events[events.release_date.ge(FIRST_DAY)]
    for number, (day, rows) in enumerate(events.groupby("release_date", sort=False), 1):
        if mode == "probe" and day not in PROBE:
            continue
        path = LOCAL / "raw" / f"{day}.json"
        if path.exists():
            bundle = common.load_json(path)
        elif mode == "audit":
            raise ValueError(f"Missing date {day}")
        else:
            if client is None:
                client = NewsClient()
            bundle = client.fetch(day, rows.stock.tolist())
            common.atomic_json(path, bundle)
        if bundle["symbols"] != sorted(rows.stock) or bundle["date"] != day:
            raise ValueError(f"Mismatched date cache {day}")
        if mode != "audit":
            print(day, bundle["symbols"], len(bundle["news"]))
        for record in bundle["news"]:
            match = flash(record, day)
            if match is not None:
                observations.append(match)
    if client is not None:
        client.connection.close()
    if mode != "probe":
        summarize(full_events, observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["probe", "fetch", "audit"])
    run(parser.parse_args().mode)
