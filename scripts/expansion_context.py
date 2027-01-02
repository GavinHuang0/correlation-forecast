"""Construct the 34 v2 one-session context features for added training names."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import build_additional_quant_features as quant
from scripts import forecast_transfer as ft
from scripts import fetch_alpaca_bars as api
from scripts.correlation_training import build_modeling_panel as schema


BASE = Path("data/prices/expansion")
CFG = Path("config/price_expansion.json")
DEST = ft.ROOT / "expansion/context"
OUTPUT = ft.OUT / "expansion/context.parquet"
CAL = quant.DEFAULT_CALENDAR
START = pd.Timestamp("2022-11-01")
END = pd.Timestamp("2026-06-30")
KEYS = ["forecast_date", "sector", "stock"]
GROUP = KEYS[:2]
FEATURES = [*schema.DENSE_CONTEXT_FEATURES, *schema.VOLATILITY_FEATURES, *schema.EXTENDED_FEATURES]
SHARED = [
    *schema.DENSE_CONTEXT_FEATURES[1:], *schema.VOLATILITY_FEATURES[1:],
    *(name for name in schema.EXTENDED_FEATURES if name.startswith("sector_")),
]
REG = ["lagged_realized_volatility", "lagged_relative_daily_volume_20d"]
PM = ["premarket_return", "premarket_volume", "relative_premarket_volume_20d", "premarket_bar_count"]
AH = ["aftermarket_return", "aftermarket_volume", "relative_aftermarket_volume_20d"]
CONTROLS = ("AMD", "JPM", "XOM", "JNJ", "CAT")


def fixed_context(panel):
    """Extract the original ETF, six-name dispersion, macro and calendar series."""
    fixed = panel[[*GROUP, *SHARED]].drop_duplicates()
    if fixed.duplicated(GROUP).any() or not panel.groupby(GROUP).stock.nunique().eq(6).all():
        raise ValueError("Sector context varies within an original sector-date")
    return fixed


def calendar_closes(path=CAL):
    rows = json.loads(path.read_text(encoding="utf-8"))["sessions"]
    return pd.Series({pd.Timestamp(r["date"]): pd.Timedelta(r["close"]+":00") for r in rows})


def validate_extended(bars, closes):
    """Check the exchange-local minute bounds, including official early closes."""
    local = bars.timestamp_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    day = local.dt.normalize()
    start = local - day
    if (bars.duplicated(["symbol", "timestamp_utc"]).any()
            or not day.eq(bars.trade_date).all() or not day.between(START, END).all()
            or not day.isin(closes.index).all() or not start.mod(pd.Timedelta(minutes=15)).eq(pd.Timedelta(0)).all()):
        raise ValueError("Invalid extended bar date, grid or uniqueness")
    pre = bars.session.eq("premarket") & start.ge(pd.Timedelta(hours=4)) & start.lt(pd.Timedelta(hours=9))
    after = bars.session.eq("aftermarket") & start.ge(day.map(closes)) & start.lt(pd.Timedelta(hours=20))
    if not (pre | after).all():
        raise ValueError("Outside premarket or aftermarket window")
    values = bars[["open", "close", "volume"]].to_numpy(float)
    if not np.isfinite(values).all() or (values[:, :2] <= 0).any() or (values[:, 2] < 0).any():
        raise ValueError("Invalid extended bar values")


def stock_context(rth, extended, sessions, expected):
    """Compute lagged inputs on the full calendar before restricting to model dates."""
    daily = quant.aggregate_regular_bars(rth, sessions, expected).set_index("trade_date")
    daily = daily.loc[sessions]
    if not daily.index.equals(sessions):
        raise ValueError("Expected one regular price series")
    stock = daily[REG].copy()
    for name, cols in (("premarket", PM), ("aftermarket", AH)):
        bars = extended.loc[extended.session.eq(name)]
        if bars.empty:
            frame = pd.DataFrame(np.nan, index=sessions, columns=cols+["premarket_last_close"])
        else:
            frame = quant.aggregate_extended_bars(bars, name, sessions).set_index("trade_date").loc[sessions]
        if name == "premarket":
            stock[PM] = frame[PM]
            stock["stock_overnight_return"] = frame.premarket_last_close / daily.rth_close.shift(1) - 1
        else:
            stock[["prior_"+c for c in AH]] = frame[AH].shift(1)
    stock["stock_premarket_available"] = stock.premarket_bar_count.notna().astype("int8")
    stock["stock_prior_aftermarket_available"] = stock.prior_aftermarket_return.notna().astype("int8")
    return stock.rename_axis("forecast_date").reset_index()


def join_context(shared, own, sector, symbol):
    left = shared[shared.sector.eq(sector)]
    out = left.merge(own, on="forecast_date", validate="one_to_one")
    out["stock_minus_sector_overnight_return"] = out.stock_overnight_return - out.sector_overnight_return
    out["stock"] = symbol
    if len(out) != len(left) or len(out) == 0 or np.isinf(out[FEATURES].to_numpy(float)).any():
        raise ValueError(f"Unexpected context coverage for {symbol}")
    return out[KEYS+FEATURES]


def old_extended(sessions, hashes):
    parts = []
    # Daily archives contain all 36 symbols. Load one month at a time to keep memory bounded.
    for window in ("premarket", "aftermarket"):
        paths = [quant.DEFAULT_EXTENDED_DIR / window / str(day.year) / f"{day.date()}.csv.gz"
                 for day in sessions if START <= day <= END]
        for i in range(0, len(paths), 25):
            batch = paths[i:i+25]
            for path in batch:
                meta = json.loads(path.with_suffix("").with_suffix(".manifest.json").read_bytes())
                if meta["status"] != "complete" or ft.common.sha256_file(path) != meta["csv_sha256"]:
                    raise ValueError(f"Invalid original price chunk {path}")
                hashes[path.as_posix()] = meta["csv_sha256"]
            bars = quant.read_bar_files(batch)
            parts.append(bars[bars.symbol.isin(CONTROLS)].assign(session=window))
    return pd.concat(parts, ignore_index=True)


def new_extended(symbol, hashes):
    paths = [BASE / "extended" / symbol / f"{year}.csv.gz" for year in range(START.year, END.year+1)]
    parts = []
    for path in paths:
        hashes[path.as_posix()] = ft.common.sha256_file(path)
        meta = json.loads(path.with_suffix("").with_suffix(".manifest.json").read_bytes())
        if (hashes[path.as_posix()] != meta["csv_sha256"] or meta["symbol"] != symbol
                or meta["calendar_sha256"] != hashes[CAL.as_posix()] or meta["timeframe"] != "15Min"
                or meta["feed"] != "sip" or meta["adjustment"] != "all"):
            raise ValueError(f"Unexpected extended price metadata for {path}")
        parts.append(pd.read_csv(path, usecols=["symbol", "session", "trade_date", "timestamp_utc",
                                               "open", "close", "volume"]))
    bars = pd.concat(parts, ignore_index=True)
    bars["trade_date"] = pd.to_datetime(bars.trade_date)
    bars["timestamp_utc"] = pd.to_datetime(bars.timestamp_utc, utc=True)
    if set(bars.symbol) != {symbol}:
        raise ValueError(f"Wrong extended ticker for {symbol}")
    return bars


def wait_for_stock(symbol, reg_dir, deadline):
    labels = [c.label for c in api.yearly_chunks(api.DEFAULT_START, END.date())]
    paths = [reg_dir / symbol / f"{key}.manifest.json" for key in labels]
    paths.extend(BASE/"extended"/symbol/f"{year}.manifest.json" for year in range(START.year, END.year+1))
    while not all(p.is_file() for p in paths):
        if time.monotonic() >= deadline:
            raise ValueError(f"Incomplete download for {symbol}")
        time.sleep(5)


def audit_prices(symbol, sessions, closes):
    """Check annual chunk metadata, local timestamps, OHLC order and gross discontinuities."""
    prices = []
    cal_hash = ft.common.sha256_file(CAL)
    for chunk in api.yearly_chunks(api.DEFAULT_START, END.date()):
        paths = [BASE/"15min/sip/all"/symbol/f"{chunk.label}.csv.gz"]
        if chunk.end >= START.date():
            paths.append(BASE/"extended"/symbol/f"{chunk.start.year}.csv.gz")
        for i, path in enumerate(paths):
            meta = json.loads(path.with_suffix("").with_suffix(".manifest.json").read_bytes())
            x = pd.read_csv(path, parse_dates=["timestamp_utc", "trade_date"])
            if not i:
                x["session"] = "regular"
            req = meta if i else meta["request"]
            if (ft.common.sha256_file(path) != meta["csv_sha256"]
                    or (meta["calendar_sha256"] if i else meta["market_calendar"]["sha256"]) != cal_hash
                    or len(x) != meta["rows" if i else "row_count"]
                    or (req["feed"],req["adjustment"],req["timeframe"]) != ("sip","all","15Min")
                    or not x.symbol.eq(symbol).all() or not x.trade_date.dt.year.eq(chunk.start.year).all()
                    or x.isna().any().any() or not x.timestamp_utc.is_monotonic_increasing):
                raise ValueError(f"Invalid annual archive {path}")
            prices.append(x)
    data = pd.concat(prices,ignore_index=True).sort_values("timestamp_utc")
    local = data.timestamp_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    dt = data.trade_date
    time_of_day = local-dt
    is_reg = data.session.eq("regular")
    if (data.timestamp_utc.duplicated().any() or not dt.isin(sessions).all()
            or not local.dt.normalize().eq(dt).all() or not time_of_day.eq(pd.to_timedelta(data.bar_start_et)).all()
            or not time_of_day.mod(pd.Timedelta(minutes=15)).eq(pd.Timedelta(0)).all()
            or (is_reg & (~time_of_day.ge(pd.Timedelta("09:30:00")) | ~time_of_day.lt(dt.map(closes)))).any()):
        raise ValueError(f"Invalid timestamps for {symbol}")
    validate_extended(data[~is_reg], closes)
    prices = data[["open","high","low","close"]].to_numpy(float)
    if (not np.isfinite(prices).all() or (prices <= 0).any() or (data.volume<0).any()
            or (data.low>data[["close","open"]].min(axis=1)).any()
            or (data.high<data[["close","open"]].max(axis=1)).any()):
        raise ValueError(f"Invalid price/volume for {symbol}")
    records, flags = [], []
    for session, group in data.groupby("session"):
        daily = group.groupby("trade_date").agg(o=("open","first"), c=("close","last"), count=("close","size"))
        eligible = sessions if session == "regular" else sessions[sessions >= START]
        daily = daily.reindex(eligible)
        within = group.high/group.low-1
        close_move = group.close/group.groupby("trade_date").close.shift()-1
        changes = {"range":within, "close_step":close_move}
        if session == "regular":
            changes["overnight"] = daily.o/daily.c.shift()-1
        for kind, change in changes.items():
            for idx, pct in change[change.abs().gt(.2)].items():
                date = idx if kind == "overnight" else group.at[idx, "timestamp_utc"]
                flags.append(dict(stock=symbol, session=session, kind=kind, time=str(date), change=pct))
        records.append(dict(stock=symbol, session=session, rows=len(group), expected_dates=len(eligible),
                    dates=int(daily["count"].count()), median_bars=float(daily["count"].fillna(0).median()),
                    zero_volume=int(group.volume.eq(0).sum()), max_range=within.max(),
                    max_abs_close_step=close_move.abs().max(),
                    max_abs_overnight=changes["overnight"].abs().max() if session=="regular" else np.nan))
    return records, flags


def quality(wait_seconds):
    sessions = quant.load_official_sessions(CAL)
    closes = calendar_closes()
    deadline = time.monotonic()+wait_seconds
    rows, flags = [], []
    for sector in json.loads(CFG.read_bytes())["sectors"]:
        for symbol in sector["add"]:
            wait_for_stock(symbol,BASE/"15min/sip/all",deadline)
            stats, large = audit_prices(symbol,sessions,closes)
            rows.extend(stats)
            flags.extend(large)
            print(symbol, len(large), "large moves", flush=True)
    ft.csv(DEST/"prices.csv",rows)
    ft.csv(DEST/"large_moves.csv",pd.DataFrame(flags,columns=["stock","session","kind","time","change"]))


def opening_reversals(bars, sessions):
    """Flag opens over 10% away from both previous and first-bar closes on the same side."""
    opening = bars[bars.bar_start_et.eq("09:30:00")].set_index("trade_date").reindex(sessions)
    previous = bars.groupby("trade_date").close.last().reindex(sessions).shift(1)
    x, y = opening.open/previous-1, opening.open/opening.close-1
    keep = (x.gt(.1)&y.gt(.1)) | (x.lt(-.1)&y.lt(-.1))
    output = pd.DataFrame(dict(date=sessions, vs_prior=x, vs_first_close=y))
    return output.loc[keep].reset_index(drop=True)


def audit_openings():
    sessions = quant.load_official_sessions(CAL)
    config = json.loads(CFG.read_bytes())["sectors"]
    frames = []
    for group in config:
        for source, tickers in (("original",group["stocks"]), ("added",group["add"]),
                                ("benchmark",[group["benchmark"]])):
            root = BASE/"15min/sip/all" if source=="added" else quant.DEFAULT_REGULAR_DIR
            for ticker in tickers:
                paths = quant.completed_csv_paths(root/ticker,verify_hashes=True)
                if len(paths) != 11:
                    raise ValueError(f"Incomplete regular files for {ticker}")
                bars = pd.concat([pd.read_csv(path, usecols=["trade_date","bar_start_et","open","close"],
                                            parse_dates=["trade_date"]) for path in paths],ignore_index=True)
                alerts = opening_reversals(bars,sessions)
                frames.append(alerts.assign(symbol=ticker,source=source,sector=group["name"]))
    ft.csv(DEST/"opening_reversals.csv",pd.concat(frames,ignore_index=True).sort_values(["date","symbol"]))


def run(controls=False, wait_seconds=0):
    sessions = quant.load_official_sessions(CAL)
    if sessions[-1] != END:
        raise ValueError("Calendar must end with 2026 H1")
    expected = quant.load_expected_regular_interval_keys(CAL)
    closes = calendar_closes()
    panel = pd.read_parquet(ft.PATHS.panel, columns=KEYS+FEATURES)
    shared = fixed_context(panel)
    hashes = {path.as_posix(): ft.common.sha256_file(path) for path in (ft.PATHS.panel, CAL)}
    if controls:
        names = {p.stock:p.sector for p in quant.load_pairs(quant.DEFAULT_CONFIG) if p.stock in CONTROLS}
        reg_dir = quant.DEFAULT_REGULAR_DIR
        old = old_extended(sessions, hashes)
    else:
        config = json.loads(CFG.read_bytes())
        hashes[CFG.as_posix()] = ft.common.sha256_file(CFG)
        names = {symbol:g["name"] for g in config["sectors"] for symbol in g["add"]}
        reg_dir = BASE / "15min/sip/all"
        if len(names)!=20 or set(names).intersection(panel.stock):
            raise ValueError("Expected twenty training-only tickers")
    outputs, records = [], []
    deadline = time.monotonic()+wait_seconds
    for symbol, sector in names.items():
        if not controls:
            wait_for_stock(symbol, reg_dir, deadline)
        paths = quant.completed_csv_paths(reg_dir / symbol, verify_hashes=True)
        if [p.name for p in paths] != [f"{c.label}.csv.gz" for c in api.yearly_chunks(api.DEFAULT_START, END.date())]:
            raise ValueError(f"Unexpected regular files for {symbol}")
        hashes.update({p.as_posix(): ft.common.sha256_file(p) for p in paths})
        rth = quant.read_bar_files(paths)
        if set(rth.symbol) != {symbol} or not rth.trade_date.isin(sessions).all():
            raise ValueError(f"Unexpected regular ticker/date for {symbol}")
        ext = old.loc[old.symbol.eq(symbol)] if controls else new_extended(symbol, hashes)
        validate_extended(ext, closes)
        own = stock_context(rth, ext, sessions, expected)
        frame = join_context(shared, own, sector, symbol)
        record = dict(stock=symbol, sector=sector, observations=len(frame), regular_bars=len(rth),
                      extended_bars=len(ext), **frame[FEATURES].count().to_dict())
        if controls:
            reference = panel[panel.stock.eq(symbol)].sort_values(KEYS).reset_index(drop=True)
            frame = frame.sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(frame[KEYS], reference[KEYS], check_dtype=False)
            x,y = frame[FEATURES].to_numpy(float), reference[FEATURES].to_numpy(float)
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-12, equal_nan=True)
            record["max_difference"] = np.nanmax(np.abs(x-y))
        records.append(record)
        outputs.append(frame)
        print(symbol, len(frame), "rows", flush=True)
    result = pd.concat(outputs,ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    if len(result) != (1 if controls else 4)*len(shared) or result.duplicated(KEYS).any():
        raise ValueError("Unbalanced expansion context")
    name = "controls" if controls else "features"
    if not controls:
        ft.common.atomic_parquet(OUTPUT,result)
        hashes[OUTPUT.as_posix()] = ft.common.sha256_file(OUTPUT)
    ft.csv(DEST / f"{name}.csv", records)
    ft.common.atomic_json(DEST / f"{name}.json", dict(rows=len(result), columns=FEATURES,
                          n_files=len(hashes), inputs_digest=ft.common.sha256_json(hashes),
                          files=hashes if not controls else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--controls",action="store_true")
    group.add_argument("--quality",action="store_true")
    group.add_argument("--openings",action="store_true")
    parser.add_argument("--wait-seconds",type=int,default=0,help="Allow background downloads to complete")
    args = parser.parse_args()
    if args.openings:
        audit_openings()
    elif args.quality:
        quality(args.wait_seconds)
    else:
        run(args.controls, args.wait_seconds)
