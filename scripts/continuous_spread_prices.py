"""Verified session endpoints for adjusted-price holdings spanning nights."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import build_bollerslev_core_features as core
from scripts import stock_etf_spread_backtest as spread


OUT = Path("outputs/spread_return/v2")
REFERENCE = Path("outputs/spread_return/v1/daily_assets.parquet")
REFERENCE_MANIFEST = Path("experiments/spread_return/v1/manifest.json")
BAR_PROTOCOL = Path("config/stock_etf_spread_backtest_quant_v2.json")


def official_bars(records: tuple[tuple[str, str, str], ...]) -> pd.DataFrame:
    """Build exact regular-session timestamps, including early closes and DST."""
    local = pd.DatetimeIndex(np.concatenate([
        pd.date_range(f"{day} {start}", f"{day} {end}", freq="15min", inclusive="left")
        for day, start, end in records
    ]))
    return pd.DataFrame({
        "trade_date": local.normalize(),
        "bar_start_et": local.strftime("%H:%M:%S"),
        "timestamp_utc": local.tz_localize("America/New_York").tz_convert("UTC"),
    })


def session_prices(bars: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Extract first open and last close only for a complete official bar set."""
    if bars["symbol"].nunique() != 1 or bars["timestamp_utc"].duplicated().any():
        raise ValueError("Expected one symbol and unique bar timestamps")
    values = bars[["open", "close"]].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Nonpositive or nonfinite prices")
    keys = ["trade_date", "bar_start_et", "timestamp_utc"]
    matched = bars.merge(schedule, on=keys, how="inner", validate="one_to_one")
    if len(matched) != len(bars):
        raise ValueError("Bar date, time or timestamp conflicts with official calendar")
    counts = schedule.groupby("trade_date").size()
    daily = matched.sort_values("timestamp_utc").groupby("trade_date").agg(
        symbol=("symbol", "first"), open=("open", "first"), close=("close", "last"),
        count=("timestamp_utc", "size"),
    )
    valid = daily["count"].eq(counts.reindex(daily.index))
    return daily.loc[valid, ["symbol", "open", "close"]].reset_index()


def check_against_v1(prices: pd.DataFrame, reference: pd.DataFrame) -> float:
    """Match missing sessions as well as open-to-close returns."""
    joined = prices.merge(
        reference, on=["trade_date", "symbol"], how="outer", validate="one_to_one",
        indicator=True,
    )
    if joined.empty or not joined["_merge"].eq("both").all():
        raise ValueError("Daily price coverage disagrees with v1")
    difference = (joined["close"] / joined["open"] - 1 - joined["rth_simple_return"]).abs()
    if not np.isfinite(difference).all() or difference.max() > 1e-12:
        raise ValueError("Daily open-to-close returns disagree with v1")
    return float(difference.max())


def load_prices() -> tuple[pd.DataFrame, pd.DatetimeIndex, dict]:
    """Verify source hashes on every call and cache only the endpoint extraction."""
    paths = spread.load_protocol(BAR_PROTOCOL)["inputs"]
    universe = Path(paths["price_universe"])
    calendar = Path(paths["calendar"])
    sessions = core.load_official_sessions(calendar)
    symbols = {s for sector in core.load_sectors(universe)
               for s in (*sector.stocks, sector.benchmark)}
    chunks = core.snapshot_completed_chunks(
        Path(paths["regular_bar_dir"]), symbols, verify_hashes=True,
        build_calendar_path=calendar,
    )
    raw = {k: [chunk.csv_sha256 for chunk in v] for k, v in chunks.items()}
    source = {
        "calendar": core.sha256_file(calendar),
        "universe": core.sha256_file(universe),
        "bars": hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest(),
    }
    baseline = json.loads(REFERENCE_MANIFEST.read_bytes())["prices"]
    if any(value != baseline["source"][key] for key, value in source.items()):
        raise ValueError("Universe, calendar or adjusted SIP data changed since v1")
    source["v1_daily_assets"] = core.sha256_file(REFERENCE)
    if source["v1_daily_assets"] != baseline["sha256"]:
        raise ValueError("Daily reference failed its v1 hash check")
    source["aggregation"] = core.sha256_file(Path(__file__))
    source["bar_loader"] = core.sha256_file(Path(core.__file__))
    cache = OUT / "daily_prices.parquet"
    manifest = cache.with_suffix(".json")
    if cache.exists() and manifest.exists():
        prior = json.loads(manifest.read_bytes())
        if prior["source"] == source and prior["sha256"] == core.sha256_file(cache):
            return pd.read_parquet(cache), sessions, prior

    schedule = official_bars(core.load_calendar_records(calendar))
    frames = []
    for symbol, parts in chunks.items():
        bars = core.read_symbol_bars(parts, symbol, end=sessions[-1].date())
        frames.append(session_prices(bars, schedule))
    prices = pd.concat(frames, ignore_index=True).sort_values(
        ["trade_date", "symbol"], ignore_index=True
    )
    reference = pd.read_parquet(REFERENCE, columns=["trade_date", "symbol", "rth_simple_return"])
    gap = check_against_v1(prices, reference)
    OUT.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(cache, index=False)
    audit = {
        "source": source, "sha256": core.sha256_file(cache),
        "feed": "sip", "adjustment": "all", "timeframe": "15Min",
        "sessions": len(sessions), "symbols": len(symbols), "symbol_days": len(prices),
        "start": str(sessions[0].date()), "end": str(sessions[-1].date()),
        "absent_symbol_days": len(sessions) * len(symbols) - len(prices),
        "max_abs_v1_intraday_difference": gap,
    }
    manifest.write_bytes((json.dumps(audit, indent=2) + "\n").encode())
    return prices, sessions, audit


if __name__ == "__main__":
    print(json.dumps(load_prices()[2], indent=2))
