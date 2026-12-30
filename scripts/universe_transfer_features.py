"""Rebuild the frozen spread and ETF-correlation inputs for experiment 10.

The 15-minute files include extended hours. Keep all planned stock/dates
regardless of subsequent observations. Only the official calendar determines
the final eligible start, and no forward targets enter this feature frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import build_additional_quant_features as context
from scripts import build_bollerslev_core_features as core
from scripts import continuous_spread_prices as execution
from scripts import stock_etf_spread_backtest as spread
from scripts.correlation_training import build_modeling_panel as schema


ROOT = Path("data/experiment10")
PROTOCOL = Path("config/stock_etf_spread_backtest_quant_v2.json")
CORE = [*schema.ETF_PAIR_FEATURES, *schema.SECTOR_STATE_FEATURES]
CONTEXT = [*schema.DENSE_CONTEXT_FEATURES, *schema.VOLATILITY_FEATURES, *schema.EXTENDED_FEATURES]


def _snapshot(root, symbols, calendar_digest, sessions):
    """Verify symbol, bar contract, calendar and bytes before reading prices."""
    by_symbol = {}
    for symbol in sorted(symbols):
        directory = root / "bars/15min/sip/all" / symbol
        paths = context.completed_csv_paths(directory, verify_hashes=True)
        if not paths:
            raise FileNotFoundError(f"No complete bars for {symbol} at {directory}")
        coverage = np.zeros(len(sessions), dtype=int)
        for path in paths:
            record = json.loads(core.manifest_path_for_csv(path).read_bytes())
            request = record["request"]
            if (record["symbol"] != symbol or request["feed"] != "sip"
                    or request["timeframe"].lower() != "15min" or request["adjustment"] != "all"
                    or request["regular_session_only"] is not False
                    or record["market_calendar"]["sha256"] != calendar_digest):
                raise ValueError(f"Incorrect price source, session filter or calendar for {path}")
            first = pd.Timestamp(record["chunk"]["start"])
            last = pd.Timestamp(record["chunk"]["end"])
            coverage += (sessions >= first) & (sessions <= last)
        invalid = sessions[coverage != 1]
        if len(invalid):
            raise ValueError(f"Missing or overlapping chunks for {symbol} on {invalid[0].date()}")
        by_symbol[symbol] = paths
    return by_symbol


def split_bars(bars, records):
    """Use official closes, including half-days, and completed bars through 09:00 ET."""
    if bars.empty or bars.symbol.nunique() != 1 or bars.timestamp_utc.duplicated().any():
        raise ValueError("Expected unique bars for a single symbol")
    times = bars.timestamp_utc.dt.tz_convert("America/New_York")
    if (not times.dt.strftime("%H:%M:%S").eq(bars.bar_start_et).all()
            or not times.dt.tz_localize(None).dt.normalize().eq(bars.trade_date).all()
            or not times.dt.minute.mod(15).eq(0).all() or not times.dt.second.eq(0).all()):
        raise ValueError("Bar timestamp conflicts with its local date, time or 15-minute interval")
    opens = bars.trade_date.map({pd.Timestamp(day): start + ":00" for day, start, _ in records})
    closes = bars.trade_date.map({pd.Timestamp(day): end + ":00" for day, _, end in records})
    time = bars.bar_start_et
    regular = bars[time.ge(opens) & time.lt(closes)]
    pre = bars[opens.notna() & time.ge("04:00:00") & time.lt("09:00:00")]
    post = bars[time.ge(closes) & time.lt("20:00:00")]
    return regular, pre, post


def _lagged_inputs(returns, prices, sector, sessions, protocol):
    """Generalize the training panel's strict peer coverage to any sector size.

    Compute historical RTH moments on sessions with a complete stock/ETF
    interval set for every constituent. Beta and divergence use their own
    available stock and ETF returns, as in the original spread experiment.
    """
    names = [*sector.stocks, sector.benchmark]
    levels = prices[prices.symbol.isin(names)].pivot(
        index="trade_date", columns="symbol", values=["open", "close"]
    ).reindex(sessions)
    daily = np.log(levels["close"] / levels["open"])
    complete = daily[names].notna().all(axis=1)
    intraday = pd.concat([
        returns[symbol].loc[lambda x: x.interval_key.ne("overnight")]
        .set_index(["trade_date", "interval_key"]).log_return.rename(symbol)
        for symbol in names
    ], axis=1, join="inner")
    realized = intraday.pow(2).groupby(level="trade_date").sum()
    cov = intraday.mul(intraday[sector.benchmark], axis=0).groupby(level="trade_date").sum()

    def prior_week(values):
        return values.reindex(sessions).where(complete, axis=0).shift(1).rolling(5, min_periods=5).sum()

    variances = prior_week(realized)
    covariance = prior_week(cov)
    lagged = daily.where(complete, axis=0).shift(1)
    settings = protocol["signal"]
    frames = []
    for stock in sector.stocks:
        etf = sector.benchmark
        features = spread.rolling_beta_and_divergence(
            daily[stock], daily[etf], beta_window=settings["beta_window_sessions"],
            beta_minimum=settings["beta_minimum_sessions"],
            divergence_window=settings["divergence_lookback_sessions"],
            beta_lower=settings["beta_clip_lower"], beta_upper=settings["beta_clip_upper"],
        )
        rho = core.component_correlation(covariance[stock], variances[stock], variances[etf])
        frames.append(features.assign(
            sector=sector.name, stock=stock, benchmark=etf,
            persistence_correlation=rho, etf_rth_rc_w=rho,
            history_etf_stock_rth_log_return_lag1=lagged[stock],
            history_etf_benchmark_rth_log_return_lag1=lagged[etf],
        ).reset_index())
    return pd.concat(frames, ignore_index=True)


def _entry_dates(sessions, start, end):
    dates = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
    if len(dates) < 5 or dates[-1] != pd.Timestamp(end):
        raise ValueError("Need at least five full sessions ending on the requested session")
    if sessions.get_loc(dates[0]) <= core.DEFAULT_EXPONENTIAL_WINDOW:
        raise ValueError("Insufficient history for 500 completed overnight-inclusive sessions")
    return dates[:-4]


def build(root=ROOT, *, start="2026-08-03", end="2026-12-28", calendar=None):
    """Return raw model inputs, execution prices, full session index and provenance."""
    root = Path(root)
    if calendar is None:
        calendars = list((root / "bars/calendar").glob("*.json"))
        if len(calendars) != 1:
            raise ValueError("Specify one official calendar")
        calendar = calendars[0]
    calendar = Path(calendar)
    universe, official = root / "universe.json", root / "official"
    sectors = core.load_sectors(universe)
    symbols = {s for sector in sectors for s in (*sector.stocks, sector.benchmark)}
    sessions = core.load_official_sessions(calendar)
    entry_dates = _entry_dates(sessions, start, end)
    records = core.load_calendar_records(calendar)
    expected = core.expected_interval_keys(records, include_overnight=False)
    schedule = execution.official_bars(records)
    sources = [universe, calendar, PROTOCOL, official / "fred_market_series.csv",
               official / "macro_release_calendar.csv"]
    hashes = {path.as_posix(): core.sha256_file(path) for path in sources}
    by_symbol = _snapshot(root, symbols, hashes[calendar.as_posix()], sessions)
    regular, pre, post, endpoints, returns = [], [], [], [], {}
    for symbol, paths in by_symbol.items():
        bars = context.read_bar_files(paths)
        if not bars.symbol.eq(symbol).all():
            raise ValueError(f"Wrong ticker in bars for {symbol}")
        rth, morning, evening = split_bars(bars, records)
        regular.append(rth)
        pre.append(morning)
        post.append(evening)
        endpoints.append(execution.session_prices(rth, schedule))
        returns[symbol] = core.build_interval_returns(rth, official_sessions=sessions)
    prices = pd.concat(endpoints, ignore_index=True).sort_values(
        ["trade_date", "symbol"], ignore_index=True
    )
    context_frame = context.build_panel(
        pd.concat(regular, ignore_index=True), pd.concat(pre, ignore_index=True),
        pd.concat(post, ignore_index=True), pairs=context.load_pairs(universe),
        official_dir=official, include_factor_feature=False, official_sessions=sessions,
        expected_regular_interval_keys=expected,
    )
    # An absent extended-hours series is missing, never a fabricated zero return.
    for field in schema.EXTENDED_FEATURES:
        if field not in context_frame:
            context_frame[field] = np.nan
    core_frame, coverage = core.build_core_panel(
        returns, sectors, sessions, min_exponential_valid=490, min_exponential_weight_fraction=.99,
        minimum_sector_pair_fraction=1., require_complete=False,
        expected_keys=core.expected_interval_keys(records, include_overnight=True),
    )
    core_frame = core_frame.rename(columns={
        column: "etf_" + column for column in core.FEATURE_COLUMNS if not column.startswith("sector_")
    })
    # Join onto the planned calendar. The presence of a future price cannot add
    # or remove an entry or change its information date.
    protocol = spread.load_protocol(PROTOCOL)
    frame = pd.concat([
        _lagged_inputs(returns, prices, sector, sessions, protocol) for sector in sectors
    ], ignore_index=True)
    frame = frame[frame.forecast_date.isin(entry_dates)].copy()
    for source, columns in [(core_frame, CORE), (context_frame, CONTEXT)]:
        frame = frame.merge(source[schema.KEYS + columns], on=schema.KEYS, how="left",
                            validate="one_to_one")
    frame["asof_session"] = sessions.take(sessions.get_indexer(frame.forecast_date) - 1)
    frame = frame.sort_values(["forecast_date", "sector", "stock"], ignore_index=True)
    if len(frame) != len(entry_dates) * sum(len(sector.stocks) for sector in sectors):
        raise ValueError("Incomplete fixed membership panel")
    missing = frame.isna().sum()
    audit = {
        "input_sha256": hashes,
        "verified_chunks_sha256": context.snapshot_digest([p for paths in by_symbol.values() for p in paths]),
        "rows": len(frame), "entry_dates": len(entry_dates), "stocks": int(frame.stock.nunique()),
        "first_entry": str(entry_dates[0].date()), "last_entry": str(entry_dates[-1].date()),
        "missing_by_column": {name: int(n) for name, n in missing.items() if n},
        "missing_price_sessions": int(len(sessions) * len(symbols) - len(prices)),
        "core_coverage": coverage,
    }
    return frame, prices, sessions, audit
