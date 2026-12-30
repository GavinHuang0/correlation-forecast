"""Experiment 12. Validate the dated rosters and build pre-open panels.

The wider replay and the first post-replay signal use three disjoint bar
archives. The scheduled holdout uses its own full snapshot. Never change
any of the earlier input files or impute a future execution price.
"""

from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import pandas as pd

from scripts import continuous_spread_data as data
from scripts import fetch_official_quant_data as official_data
from scripts import sector_benchmark_experiment as v11
from scripts import universe_transfer_download as download
from scripts import universe_transfer_experiment as v10
from scripts import universe_transfer_features as features
from scripts.build_bollerslev_core_features import sha256_file
from scripts.spread_return_experiment import write_json


PROTOCOL = Path("config/spread_return_v12.json")
ROOT = Path("data/experiment12")
ARCHIVE = Path("outputs/spread_return/v12")
RESULTS = Path("experiments/spread_return/v12")
SCHEDULE = ROOT / "probe/calendar/2026-12-29_2027-06-30.json"
NY = ZoneInfo("America/New_York")


def design():
    data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    spec = json.loads(PROTOCOL.read_bytes())
    for name, digest in spec["locks"].items():
        data._verify(Path(name), digest)
    for version in (10, 11):
        manifest = RESULTS.parent / f"v{version}/manifest.json"
        for path, digest in json.loads(manifest.read_bytes())["sha256"].items():
            if path.endswith(".py"):
                data._verify(Path(path), digest)
    v10.load_spec()
    _, cfg = v11.load_design()
    return spec, cfg


def cohort(spec, which):
    study = spec[which]
    source = Path(study["roster"])
    digest = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != study["roster_sha256_lf"]:
        raise ValueError("Disclosure roster changed")
    rows = pd.read_csv(source)
    if not rows.filed.lt(study["warmup"]).all() or not rows.as_of.eq(study["as_of"]).all():
        raise ValueError("Disclosure date inconsistent with signal history")
    rows = rows.sort_values(["sector", "reported_rank"], ignore_index=True)
    if rows.duplicated(["sector", "reported_rank"]).any() or rows.stock.duplicated().any():
        raise ValueError("Duplicate disclosure row")
    # Exclusions are fixed from listing history known before the holdout.
    excluded = study.get("ineligible", [])
    if not set(excluded).issubset(rows.stock):
        raise ValueError("Unexpected history exclusion")
    rows = rows[~rows.stock.isin(excluded)].copy()
    rows["filing_rank"] = rows.reported_rank
    rows["reported_rank"] = rows.groupby("sector").cumcount() + 1
    original = json.loads(Path("config/price_universe.json").read_bytes())
    settings = {"evaluation": {"start": study["warmup"], "end": study["end"]},
                "studies": {"expanded": 15, "new_only": 0}}
    members, universe = v10.validate_membership(rows, original, settings)
    previous = pd.read_csv("config/spread_return_v10_membership.csv")
    members["added"] = ~members.stock.isin(previous.stock)
    unfamiliar = members[members.new_stock & members.added].groupby("sector").head(4)
    members["new_only"] = members.index.isin(unfamiliar.index)
    if which == "replay":
        top = members[members.reported_rank.le(10)]
        keys = ["benchmark", "stock", "reported_rank"]
        if (set(map(tuple, top[keys].values)) != set(map(tuple, previous[keys].values))
                or len(unfamiliar) != 20):
            raise ValueError("Expected the full original roster and four unseen names per sector")
    universe.update(description=f"Experiment 12 {which} cohort", regular_session_only=False,
                    controls=[])
    folder = ROOT if which == "replay" else ROOT / which
    folder.mkdir(exist_ok=True, parents=True)
    write_json(folder / "universe.json", universe)
    return members.reset_index(drop=True), folder


def available(study, today=None):
    # Require a fully elapsed New York day for historical all-hours files.
    today = today or datetime.now(NY).date()
    return today > date.fromisoformat(study["end"])


def calendar_check(spec):
    payload = json.loads(SCHEDULE.read_bytes())
    dates = payload["sessions"]
    if hashlib.sha256(json.dumps(dates, sort_keys=True).encode()).hexdigest() != spec["calendar_sha256"]:
        raise ValueError("Official schedule changed. Review exchange closures before scoring.")
    forward = spec["forward"]
    planned = [d["date"] for d in dates if d["date"] >= forward["warmup"]]
    if (dates[0]["date"] != spec["signal"]["entry"] or dates[4]["date"] != spec["signal"]["exit"]
            or planned[20] != forward["start"] or planned[-1] != forward["end"]
            or len(planned) - 20 != forward["sessions"] or len(planned) - 24 != forward["entries"]):
        raise ValueError("Unexpected official sessions")
    return planned


def fetch(spec, which):
    """Use the project downloader in a dedicated process, with no order API."""
    members, root = cohort(spec, which)
    if not available(spec[which]):
        raise ValueError("Requested evaluation period has not ended")
    bars = download.bars
    if not SCHEDULE.exists():
        client = bars.AlpacaClient(bars.load_credentials(Path(".env")), timeout=60, retries=5,
                                   request_pause=1.5)
        bars.load_or_fetch_market_calendar(client, start=date.fromisoformat(spec["signal"]["entry"]),
                                           end=date.fromisoformat(spec["forward"]["end"]),
                                           output_dir=ROOT / "probe", api_base="auto", overwrite=False)
    calendar_check(spec)
    symbols = sorted(set(members.stock) | set(members.benchmark))
    if which == "replay":
        folder = root / "bars/calendar"
        folder.mkdir(parents=True, exist_ok=True)
        source = v10.ROOT / "bars/calendar/2024-01-01_2026-12-28.json"
        if not (folder / source.name).exists():
            shutil.copyfile(source, folder / source.name)
        data._verify(folder / source.name, sha256_file(source))
        jobs = [(root, "2024-01-01", spec[which]["end"], sorted(members[members.added].stock)),
                (root / "latest", spec["signal"]["entry"], spec["signal"]["entry"], symbols)]
    else:
        jobs = [(root, "2024-01-01", spec[which]["end"], symbols)]
    original = download.ROOT, download.START, download.END
    try:
        for folder, start, end, names in jobs:
            download.ROOT, download.START, download.END = folder, date.fromisoformat(start), date.fromisoformat(end)
            download.fetch(names, 6)
    finally:
        download.ROOT, download.START, download.END = original
    source = root / "latest" if which == "replay" else root
    last = spec["signal"]["entry"] if which == "replay" else spec[which]["end"]
    manifest = source / "official/manifest.json"
    if not manifest.is_file():
        official_data.fetch_all(output_dir=source / "official", start=date(2024, 1, 1),
                                end=date.fromisoformat(last), timeout=60, retries=4, pause=.2)
    verify_official(source, last)


def verify_official(root, end):
    summary = json.loads((root / "official/manifest.json").read_bytes())
    if summary["end"] != end or summary["start"] != "2024-01-01":
        raise ValueError("Wrong official market context dates")
    for field in ("fred_market_series", "macro_release_calendar"):
        data._verify(root / "official" / (field + ".csv"), summary["outputs"][field]["sha256"])


def _slices(members):
    """Validate the calendar digest of each slice against its original bars."""
    old = set(members[~members.added].stock) | set(members.benchmark)
    added = set(members[members.added].stock)
    prior = v10.ROOT / "bars/calendar/2024-01-01_2026-12-28.json"
    last = ROOT / "latest/bars/calendar/2026-12-29_2026-12-29.json"
    core = features.core
    records = core.load_calendar_records(prior) + core.load_calendar_records(last)
    history = core.load_official_sessions(prior)
    extra = core.load_official_sessions(last)
    sessions = history.append(extra)
    if (len(extra) != 1 or history[-1] != pd.Timestamp("2026-12-28")
            or extra[0] != pd.Timestamp("2026-12-29")):
        raise ValueError("Unexpected replay cutoff")
    by_name = features._snapshot(v10.ROOT, old, sha256_file(prior), history)
    digest = features.context.snapshot_digest([p for paths in by_name.values() for p in paths])
    saved = json.loads((v10.RESULTS / "summary.json").read_bytes())
    if digest != saved["inputs"]["verified_chunks_sha256"]:
        raise ValueError("Original 50-name historical snapshot changed")
    by_name.update(features._snapshot(ROOT, added, sha256_file(prior), history))
    latest = features._snapshot(ROOT / "latest", old | added, sha256_file(last), extra)
    for name, paths in latest.items():
        by_name[name].extend(paths)
    return records, sessions, by_name, [prior, last]


def replay_inputs(members, start):
    """Use v10 estimators, also returning a signal for the last observed date.

    v10.build requires four later closes. Here the last signal has no
    outcome, so use its component functions on the joined source slices.
    """
    core, context = features.core, features.context
    universe = ROOT / "universe.json"
    official = ROOT / "latest/official"
    verify_official(ROOT / "latest", "2026-12-29")
    sectors = core.load_sectors(universe)
    records, sessions, files, sources = _slices(members)
    sources.extend([universe, features.PROTOCOL, official / "fred_market_series.csv",
                    official / "macro_release_calendar.csv"])
    for source in sources[-2:]:
        data._verify(source, sha256_file(v10.ROOT / "official" / source.name))
    schedule = features.execution.official_bars(records)
    regular, early, late, marks, returns = [], [], [], [], {}
    for symbol, chunks in sorted(files.items()):
        bars = context.read_bar_files(chunks)
        if not bars.symbol.eq(symbol).all() or bars.trade_date.max() > sessions[-1]:
            raise ValueError("Unexpected stock or date in bars")
        day, pre, post = features.split_bars(bars, records)
        regular.append(day)
        early.append(pre)
        late.append(post)
        marks.append(features.execution.session_prices(day, schedule))
        returns[symbol] = core.build_interval_returns(day, official_sessions=sessions)
    prices = pd.concat(marks, ignore_index=True).sort_values(["trade_date", "symbol"], ignore_index=True)
    print("Building lagged features for", len(files), "securities", flush=True)
    market = context.build_panel(
        *(pd.concat(frames, ignore_index=True) for frames in (regular, early, late)),
        pairs=context.load_pairs(universe), official_dir=official, include_factor_feature=False,
        official_sessions=sessions,
        expected_regular_interval_keys=core.expected_interval_keys(records, include_overnight=False))
    for key in features.schema.EXTENDED_FEATURES:
        if key not in market:
            market[key] = np.nan
    pair, coverage = core.build_core_panel(
        returns, sectors, sessions, min_exponential_valid=490, min_exponential_weight_fraction=.99,
        minimum_sector_pair_fraction=1., require_complete=False,
        expected_keys=core.expected_interval_keys(records, include_overnight=True))
    pair = pair.rename(columns={key: "etf_" + key for key in core.FEATURE_COLUMNS
                                if not key.startswith("sector_")})
    protocol = features.spread.load_protocol(features.PROTOCOL)
    raw = pd.concat([features._lagged_inputs(returns, prices, sector, sessions, protocol)
                     for sector in sectors], ignore_index=True)
    raw = raw[raw.forecast_date.ge(start)]
    for table, columns in ((pair, features.CORE), (market, features.CONTEXT)):
        raw = raw.merge(table[features.schema.KEYS + columns], on=features.schema.KEYS,
                        how="left", validate="one_to_one")
    raw["asof_session"] = sessions.take(sessions.get_indexer(raw.forecast_date) - 1)
    raw = raw.sort_values(["forecast_date", "sector", "stock"], ignore_index=True)
    if len(raw) != (sessions >= start).sum() * len(members):
        raise ValueError("Incomplete forecast grid")
    chunks = [path for group in files.values() for path in group]
    audit = {"input_sha256": {p.as_posix(): sha256_file(p) for p in sources},
             "verified_chunks_sha256": context.snapshot_digest(chunks), "chunks": len(chunks),
             "core_coverage": coverage, "rows": len(raw), "stocks": len(members)}
    return raw, prices, sessions, audit
