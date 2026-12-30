"""Resumable experiment 10 data acquisition using the existing Alpaca downloader."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
import argparse

from scripts import fetch_alpaca_bars as bars


ROOT = Path("data/experiment10")
START, END = date(2024, 1, 1), date(2026, 12, 28)


def fetch(symbols, workers):
    folder = ROOT / "bars"
    client = bars.AlpacaClient(bars.load_credentials(Path(".env")), timeout=60, retries=8,
                               request_pause=1.5)
    sessions, path, digest = bars.load_or_fetch_market_calendar(
        client, start=START, end=END, output_dir=folder, api_base="auto", overwrite=False)

    def get(symbol, chunk):
        return bars.download_chunk(
            client, symbol=symbol, chunk=chunk, timeframe="15Min", feed="sip", adjustment="all",
            regular_only=False, output_dir=folder, overwrite=False, sessions=sessions,
            calendar_path=path, calendar_sha256=digest)

    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(get, s, c): (s, c.label) for s, c in bars.chunk_plan(symbols, START, END)}
        for done, job in enumerate(as_completed(jobs), 1):
            try:
                status = job.result()
                if not status["row_count"]:
                    raise ValueError("Empty price history")
            except (ValueError, OSError, bars.AlpacaDownloadError) as error:
                errors.append(jobs[job])
                print("Incomplete", jobs[job], str(error)[:120], flush=True)
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} historical chunks processed", flush=True)
    if errors:
        raise RuntimeError(f"Check missing histories {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", type=bars.parse_symbols)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    selected = args.symbols or bars.symbols_from_universe(bars.load_universe(ROOT / "universe.json"))
    fetch(selected, args.workers)
