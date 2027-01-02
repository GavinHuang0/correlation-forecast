"""5F. Retrieve only the pinned public EDGAR 8-K metadata table, without documents."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen
from urllib.error import URLError

from scripts import build_earnings_calendar as calendar

CACHE = Path("data/external/news5_filings/ziplime")
START = "2024-06-27"
END = "2026-06-30"
REPO = "ZipLime/sec-8k-events"
REVISION = "0ba73bb4ab1a0d75b9c122893d85c17ae206cbf1"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/filings/"
INDEX = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/data/filings"
MANIFEST = CACHE / "manifest.json"


def cik_map():
    f = calendar.read_filings()
    pairs = f.loc[f.accepted_date.between("2023-01-01", "2024-06-26"),
                  ["ticker", "cik"]].drop_duplicates()
    if len(pairs) != 30 or pairs.cik.nunique() != 30 or set(pairs.ticker) != set(calendar.stocks()):
        raise ValueError("Reconcile issuer mappings before download")
    return dict(sorted(pairs.itertuples(index=False, name=None)))


def obtain(fetch=False):
    if not MANIFEST.exists() and fetch:
        CACHE.mkdir(parents=True, exist_ok=True)
        with urlopen(INDEX, timeout=30) as response:
            data = json.load(response)
        result = {Path(d["path"]).name: d["lfs"]["oid"] for d in data}
        MANIFEST.write_bytes((json.dumps(dict(revision=REVISION, files=result), indent=2)+"\n").encode())
    data = json.loads(MANIFEST.read_bytes())
    files = data["files"]
    if data["revision"] != REVISION or set(files) != {f"part-{n:05}.parquet" for n in range(36)}:
        raise ValueError("Dataset layout changed")
    def checked(name):
        dest = CACHE / name
        if not dest.exists() and fetch:
            for attempt in range(3):
                try:
                    with urlopen(BASE + name, timeout=60) as response:
                        payload = response.read()
                    break
                except URLError as exc:
                    if attempt == 2 or getattr(exc, "code", None) in {401,403,429}:
                        raise
                    time.sleep(attempt+1)
            if hashlib.sha256(payload).hexdigest() != files[name]:
                raise ValueError("Failed download "+name)
            dest.write_bytes(payload)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != files[name]:
            raise ValueError("Invalid cache "+name)
        return dest
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(checked,files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    paths = obtain(parser.parse_args().fetch)
    print(len(paths), "files verified,", sum(p.stat().st_size for p in paths), "bytes")
