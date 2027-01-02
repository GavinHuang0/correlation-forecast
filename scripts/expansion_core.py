"""Compute additional training labels and prior-session features for 1B.1.

The original six names retain their sector state, trading dates and peer baskets.
Each additional name borrows five fixed peers from the corresponding six. All
lags and forward labels are constructed on the full exchange calendar first.
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import forecast_transfer as ft
from scripts.correlation_training import build_modeling_panel as schema
from scripts.transfer_history import price, target, lagged_correlations, overnight, session_bounds, LENGTHS

CONFIG = Path("config/price_expansion.json")
NEW_BARS = Path("data/prices/expansion/15min/sip/all")
OUTPUT = ft.OUT/"expansion/core.parquet"
DEST = ft.ROOT/"expansion/core"
CALENDAR = target.DEFAULT_CALENDAR
END = pd.Timestamp(ft.CONF["modeling_period_end"])
STATE = schema.SECTOR_STATE_FEATURES
DATE = "forecast_date"


def baskets(group, omit):
    original, additions = tuple(group["stocks"]), tuple(group["add"])
    if (len(original) != 6 or len(additions) != len(omit) or len(omit) != 4
            or len(set(original + additions)) != 10
            or len(set(omit)) != 4 or not set(omit) <= set(range(6))):
        raise ValueError("Expected six originals, four additions and four omissions")
    return {stock: original[:i]+original[i+1:] for stock, i in zip(additions, omit, strict=True)}


def intervals(bars, sessions):
    """Vectorized equivalent of build_interval_returns for both price contracts."""
    dates = pd.DatetimeIndex(bars.trade_date)
    ix = sessions.get_indexer(dates)
    if (ix < 0).any() or not bars.timestamp_utc.is_monotonic_increasing:
        raise ValueError("Unknown or unordered regular-session dates")
    first = np.r_[True, np.diff(ix) != 0]
    contiguous = bars.timestamp_utc.diff().eq(pd.Timedelta(minutes=15)).to_numpy()
    op, cl = (bars[c].to_numpy(float) for c in ("open","close"))
    dx = np.diff(np.log(cl), prepend=0.)
    dx[first] = [math.log(x) for x in cl[first]/op[first]]
    r = bars[["symbol","trade_date","bar_start_et"]].rename(columns={"bar_start_et":"interval_key"})
    r["log_return"] = dx
    r = r.loc[first | contiguous]
    anchors = np.flatnonzero(np.r_[False, np.diff(ix) == 1])
    o = r.loc[anchors].copy()
    o["log_return"] = [math.log(x) for x in op[anchors]/cl[anchors-1]]
    o["interval_key"] = "overnight"
    # The original full-day builder takes the first session only as an anchor.
    # A missing entire day precludes the following overnight return.
    full = pd.concat([o, r.loc[r.trade_date != dates[0]]]).sort_index(kind="stable")
    return r.reset_index(drop=True), full.reset_index(drop=True)


def stock_panel(stock, peers, name, benchmark, sessions, rth, full, keys, gaps, state):
    local = price.Sector(name, benchmark, (stock, *peers))
    etf, loo = target.build_common_rth_components(rth, local, stock, keys[0])
    pieces = []
    own = gaps[stock]
    peer_gap = pd.Series(target.exact_equal_weight_log_return(gaps[list(peers)].to_numpy()), index=sessions)
    for b, components, ref in [("etf",etf,gaps[benchmark]), ("loo",loo,peer_gap)]:
        labels = target.target_and_lag_frame(components, sessions.copy(), prefix=b).set_index(DATE)
        regular = lagged_correlations(*(labels[f"target_{b}_t1_{c}"] for c in target.COMPONENTS), LENGTHS)
        night = lagged_correlations(own*ref, own**2, ref**2, LENGTHS[1:])
        history = {f"{b}_r{k}": v for k,v in regular.items()}
        history.update({f"{b}_o{k}": v for k,v in night.items()})
        history[f"{b}_stock_gap"], history[f"{b}_benchmark_gap"] = own.shift(1), ref.shift(1)
        pieces.extend([labels, pd.DataFrame(history, index=sessions)])
    # Use the original full-day ETF eligibility rule on the previous session.
    etf_pair, _ = price.build_pair_features(full[stock], full[benchmark], sessions[1:],
        min_exponential_valid=490, min_exponential_weight_fraction=.99, expected_keys=keys[1])
    etf_pair = etf_pair.add_prefix("etf_").reindex(sessions).shift(1)
    loo_pair = target.build_loo_pair_features(full, local, stock, sessions.copy(), keys[1],
        exponential_window=500, min_exponential_valid=490, minimum_weight_fraction=.99)
    pieces.extend([etf_pair, loo_pair.set_index(DATE)])
    features = pd.concat(pieces, axis=1)
    features.index.name = DATE
    output = state.join(features, validate="1:1").dropna(subset=schema.ETF_PAIR_FEATURES)
    output["sector"], output["benchmark"], output["stock"] = name, benchmark, stock
    for h in ("t1","t2"):
        if not output[f"target_etf_{h}_fisher_z"].isna().equals(output[f"target_loo_{h}_fisher_z"].isna()):
            raise ValueError(f"Divergent eligibility for {stock} {h}")
    return output.reset_index()


def check_control(output, panel):
    old = panel.loc[panel.stock == output.stock.iloc[0], output.columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(output, old, check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
    numeric = output.select_dtypes(include="number").columns
    return dict(stock=output.stock.iloc[0], rows=len(output), fields=len(numeric),
                max_abs_difference=float((old[numeric] - output[numeric]).abs().max().max()))


def prepare(group, omit, control_only):
    name, benchmark = group["name"], group["benchmark"]
    originals = group["stocks"]
    new = {} if control_only else baskets(group, omit)
    sessions = price.load_official_sessions(CALENDAR)
    if sessions[-1] != END:
        raise ValueError("Changed exchange calendar")
    records = price.load_calendar_records(CALENDAR)
    keys = [price.expected_interval_keys(records, include_overnight=flag) for flag in (False,True)]
    bounds = session_bounds(records)
    snap = price.snapshot_completed_chunks(target.DEFAULT_REGULAR_DIR, [*originals,benchmark],
        verify_hashes=True, build_calendar_path=CALENDAR)
    if new:
        snap.update(price.snapshot_completed_chunks(NEW_BARS, new,
            verify_hashes=True, build_calendar_path=CALENDAR))
    rth, full, gaps, hashes = {}, {}, {}, {}
    for sym, chunks in snap.items():
        if {c.csv_path.name[:4] for c in chunks} != set(sessions.strftime("%Y")):
            raise ValueError(f"Missing or unexpected input year for {sym}")
        bars = price.read_symbol_bars(chunks, sym, end=END.date())
        if len(bars) != sum(c.row_count for c in chunks):
            raise ValueError(f"Bar count mismatch for {sym}")
        rth[sym], full[sym] = intervals(bars, sessions)
        gaps[sym] = overnight(bars, bounds)
        hashes.update({c.csv_path.as_posix():c.csv_sha256 for c in chunks})
    gaps = pd.DataFrame(gaps, index=sessions)
    panel = pd.read_parquet(ft.PATHS.panel, filters=[("sector","=",name)]).merge(
        pd.read_parquet(ft.hist.OUTPUT, filters=[("sector","=",name)]), on=ft.KEYS, validate="1:1")
    panel = panel.sort_values(ft.KEYS).reset_index(drop=True)
    state = panel[[DATE,"asof_session",*STATE]].drop_duplicates().set_index(DATE)
    if not state.index.is_unique or state.isna().any().any() or not panel.groupby(DATE).size().eq(6).all():
        raise ValueError("Inconsistent sector calendar or state")
    details = []
    parts = []
    for stock, peers in {originals[0]:originals[1:], **new}.items():
        d = stock_panel(stock, peers, name, benchmark, sessions, rth, full, keys, gaps, state)
        if stock == originals[0]:
            control = check_control(d, panel)
            print("control", name, control, flush=True)
            continue
        row = dict(sector=name, stock=stock, peers=" ".join(peers), original_dates=len(state),
                   core_dates=len(d), first=str(d.forecast_date.min().date()),last=str(d.forecast_date.max().date()))
        for spec in ft.core.target_specs():
            row[spec.name] = int(d[[spec.response_column,spec.persistence_column]].notna().all(axis=1).sum())
        details.append(row)
        parts.append(d)
        print(name, stock, len(d), row["t1_etf"], row["t2_loo"], flush=True)
    return parts, details, hashes, control


def build_part(group, omit, hashes):
    """Save one independently reproducible industry while other bars arrive."""
    parts, details, files, check = prepare(group, omit, False)
    file = OUTPUT.parent/"core"/(group["benchmark"]+".parquet")
    ft.common.atomic_parquet(file, pd.concat(parts, ignore_index=True))
    ft.common.atomic_json(DEST/(group["benchmark"]+".json"), dict(
        sources=hashes, files=files, details=details, check=check, sha256=price.sha256_file(file)))


def run(controls=False, jobs=2, only=None, assemble=False):
    groups = json.loads(target.DEFAULT_CONFIG.read_text(encoding="utf-8"))["sectors"]
    sources = [target.DEFAULT_CONFIG, CALENDAR, ft.PROTOCOL, ft.PATHS.panel, ft.hist.OUTPUT,
               Path("scripts/expansion_core.py"), Path("scripts/transfer_history.py"),
               Path("scripts/correlation_training/build_targets.py"),
               Path("scripts/build_bollerslev_core_features.py")]
    omit = []
    if not controls:
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        original = {g["name"]:(g["benchmark"],g["stocks"]) for g in groups}
        if len(cfg["sectors"]) != 5 or {g["name"]:(g["benchmark"],g["stocks"]) for g in cfg["sectors"]} != original:
            raise ValueError("Original groups changed")
        groups, omit = cfg["sectors"], cfg["omit_index"]
        if len({s for g in groups for s in g["stocks"] + g["add"]}) != 50:
            raise ValueError("Repeated stock")
        sources.append(CONFIG)
    hashes = {p.as_posix():price.sha256_file(p) for p in sources}
    parts, details, checks = [], [], []
    if controls:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            tasks = [pool.submit(prepare,g,omit,True) for g in groups]
            ft.csv(DEST/"controls.csv", [t.result()[3] for t in tasks])
        return
    if not assemble:
        todo = [g for g in groups if not only or g["benchmark"] in only]
        if only and len(todo) != len(only):
            raise ValueError("Unexpected industry ETF")
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            tasks = [pool.submit(build_part,g,omit,hashes) for g in todo]
            for task in tasks:
                task.result()
        if only:
            return
    files = {}
    for g in groups:
        file = OUTPUT.parent/"core"/(g["benchmark"]+".parquet")
        record = json.loads((DEST/(g["benchmark"]+".json")).read_text(encoding="utf-8"))
        if hashes != record["sources"] or price.sha256_file(file) != record["sha256"]:
            raise ValueError(f"Stale core part {file}")
        for path, digest in record["files"].items():
            if price.sha256_file(Path(path)) != digest:
                raise ValueError(f"Changed price input {path}")
        files.update(record["files"])
        parts.append(pd.read_parquet(file))
        details.extend(record["details"])
        checks.append(record["check"])
    hashes.update(files)
    ft.csv(DEST/"controls.csv", checks)
    output = pd.concat(parts, ignore_index=True).sort_values(ft.KEYS).reset_index(drop=True)
    ft.core.validate_panel_information_set(output)
    if output.stock.nunique() != 20 or output.forecast_date.max() > END:
        raise ValueError("Unexpected dates or stock count")
    history = [col for b in ft.hist.BENCHMARKS for col in ft.hist.rth_names(b)+ft.hist.overnight_names(b)]
    ft.hist.verify(output,output[ft.KEYS + history],price.load_official_sessions(CALENDAR))
    for spec in ft.core.target_specs():
        if not all(k in output for k in spec.core_features):
            raise ValueError("Incomplete predictors")
    ft.common.atomic_parquet(OUTPUT, output)
    ft.csv(DEST/"availability.csv", details)
    hashes[OUTPUT.as_posix()] = price.sha256_file(OUTPUT)
    ft.common.atomic_json(DEST/"audit.json", dict(files=hashes, rows=len(output), columns=list(output)))
    print(OUTPUT, output.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controls", action="store_true", help="Original stocks only, offline parity test")
    mode.add_argument("--only", nargs="+", help="Prepare individual industries by benchmark without assembly")
    mode.add_argument("--assemble", action="store_true", help="Verify and combine existing industry parts")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.controls, args.jobs, args.only, args.assemble)
