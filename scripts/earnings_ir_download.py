"""Cache a bounded list of public, dated issuer announcements. No API keys."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


DATA = Path("data/external/earnings_calendar/ir")
REPORT = Path("experiments/earnings_calendar/ir")
DOMAINS = {
    "C": "www.citigroup.com",
    "JPM": "www.jpmorganchase.com", "WFC": "newsroom.wf.com",
    "GS": "www.goldmansachs.com", "MS": "www.morganstanley.com",
    "NVDA": "investor.nvidia.com", "AMD": "ir.amd.com",
    "GILD": "investors.gilead.com", "MU": "investors.micron.com",
    "CAT": "investors.caterpillar.com", "BA": "boeing.mediaroom.com",
}


def cache_path(ticker, url):
    return DATA / ticker / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".html")


def fetch(ticker, url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != DOMAINS[ticker]:
        raise ValueError("Expected an allowlisted public issuer URL")
    path = cache_path(ticker, url)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = path.with_suffix(".json")
    if record.exists():
        return json.loads(record.read_text(encoding="utf-8"))
    time.sleep(1)
    info = {"ticker": ticker, "url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat()}
    request = Request(url, headers={"User-Agent": "EarningsCalendarResearch/1.0 (public IR notices)"})
    try:
        with urlopen(request, timeout=15) as response:
            raw = response.read(5_000_001)
            if len(raw) > 5_000_000:
                raise ValueError("Unexpected page size")
            info.update(status=response.status, final_url=response.url, sha256=hashlib.sha256(raw).hexdigest())
            path.write_bytes(raw)
    except HTTPError as exc:
        info.update(status=exc.code)
    except (URLError, OSError) as exc:
        info.update(status=0, reason=str(exc))
    record.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(ticker, info["status"], url, flush=True)
    return info


def issuer(args):
    ticker, urls = args
    for url in urls:
        info = fetch(ticker, url)
        if info["status"] in (401, 403, 429):
            break


def main():
    pages = json.loads((REPORT / "urls.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(issuer, pages.items()))


if __name__ == "__main__":
    main()
