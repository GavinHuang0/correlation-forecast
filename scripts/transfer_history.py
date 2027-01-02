"""Construct regular and overnight correlations from completed exchange sessions."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from scripts import build_bollerslev_core_features as price
from scripts.correlation_training import build_targets as target
from scripts.quant_deterministic_news_training_v4 import common

ROOT = Path("experiments/forecast_transfer/history")
OUTPUT = Path("outputs/forecast_transfer/history.parquet")
PANEL = Path("data/features/quant/training_v2/modeling_panel.parquet")
DENSE = Path("data/features/quant/training_v1/correlation_targets_and_loo_features.parquet")
BENCHMARKS = ("etf", "loo")
LENGTHS = (1, 5, 10, 21, 63, 126)
KEYS = ["forecast_date", "stock", "sector"]


def rth_names(benchmark):
    return [f"{benchmark}_r{length}" for length in LENGTHS]


def overnight_names(benchmark):
    return [f"{benchmark}_o{length}" for length in LENGTHS[1:]] + [
        f"{benchmark}_stock_gap", f"{benchmark}_benchmark_gap"]


def session_bounds(records):
    """Index by exchange day. The final bar starts 15 minutes before each official close."""
    dates, opening, closing = zip(*records)
    sessions = pd.DatetimeIndex(dates, name="forecast_date")
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Dates must be unique and ordered")
    final = pd.to_datetime(closing, format="%H:%M") - pd.Timedelta(minutes=15)
    return pd.DataFrame({"opening": [x + ":00" for x in opening],
                         "final": final.strftime("%H:%M:%S")}, index=sessions)


def overnight(bars, bounds):
    """Close-to-open returns require the exact boundary bars on consecutive sessions."""
    daily = bars.set_index("trade_date").join(bounds, how="inner")
    opens = daily.loc[daily.bar_start_et == daily.opening, "open"].reindex(bounds.index)
    closes = daily.loc[daily.bar_start_et == daily.final, "close"].reindex(bounds.index)
    return np.log(opens / closes.shift(1))


def lagged_correlations(cov, stock, benchmark, lengths):
    """Roll prior components on the full calendar. Missing sessions invalidate a window."""
    parts = pd.DataFrame(dict(cov=cov, stock=stock, bench=benchmark)).shift(1)
    result = {}
    for k in lengths:
        rolling = parts.rolling(k, min_periods=k).sum()
        result[k] = price.component_correlation(rolling["cov"], rolling.stock, rolling.bench)
    return result


def sector_history(daily, sector, gaps):
    """Construct both references with the same five peers used by the labels."""
    if len(sector.stocks) != 6:
        raise ValueError("Expected six stocks per sector")
    frames = []
    for stock in sector.stocks:
        x = daily.loc[daily.stock.eq(stock)].set_index("forecast_date").reindex(gaps.index)
        if not x.sector.eq(sector.name).all():
            raise ValueError(f"Unexpected dense panel dates or sector for {stock}")
        peers = [s for s in sector.stocks if s != stock]
        peer_gap = pd.Series(target.exact_equal_weight_log_return(gaps[peers].to_numpy()), index=gaps.index)
        own = gaps[stock]
        row = {"stock": stock, "sector": sector.name}
        for prefix, ref in (("etf", gaps[sector.benchmark]), ("loo", peer_gap)):
            parts = [x[f"target_{prefix}_t1_{c}"] for c in target.COMPONENTS]
            regular = lagged_correlations(*parts, LENGTHS)
            night = lagged_correlations(own * ref, own**2, ref**2, LENGTHS[1:])
            row.update({f"{prefix}_r{k}": v for k, v in regular.items()})
            row.update({f"{prefix}_o{k}": v for k, v in night.items()})
            row[f"{prefix}_stock_gap"] = own.shift(1)
            row[f"{prefix}_benchmark_gap"] = ref.shift(1)
        frames.append(pd.DataFrame(row, index=gaps.index).reset_index())
    return pd.concat(frames, ignore_index=True)


def verify(panel, features, sessions):
    if not panel[KEYS].equals(features[KEYS]) or features.duplicated(KEYS).any():
        raise ValueError("Unexpected panel keys")
    pos = sessions.get_indexer(panel.forecast_date)
    if (pos <= 0).any() or not (sessions[pos - 1] == panel.asof_session).all():
        raise ValueError("Invalid feature cutoff")
    overlaps = {}
    for prefix in BENCHMARKS:
        for name, k in (("d", 1), ("w", 5), ("m", 21)):
            v = features[f"{prefix}_r{k}"]
            old = panel[f"{prefix}_rth_rc_{name}"]
            np.testing.assert_allclose(v, old, rtol=0, atol=1e-10, equal_nan=True)
            overlaps[v.name] = dict(rows=int(v.count()), max_abs_diff=float((v-old).abs().max()))
    coverage = []
    for subset, sample in [("full", features), ("study", features[features.forecast_date >= "2024-01-01"])]:
        for col in features.columns.difference(KEYS):
            v = sample[col]
            if np.isinf(v).any() or v.isna().all():
                raise ValueError(f"Invalid {col}")
            coverage.append({"sample": subset, "feature": col, "rows": len(v), "available": v.count(),
                             "missing": v.isna().sum(), "coverage_pct": 100*v.notna().mean()})
    return overlaps, pd.DataFrame(coverage)


def main():
    calendar, config = target.DEFAULT_CALENDAR, target.DEFAULT_CONFIG
    sectors = price.load_sectors(config)
    symbols = {s for g in sectors for s in [*g.stocks, g.benchmark]}
    bounds = session_bounds(price.load_calendar_records(calendar))
    snapshot = price.snapshot_completed_chunks(target.DEFAULT_REGULAR_DIR, symbols,
                                               verify_hashes=True, build_calendar_path=calendar)
    gaps = {}
    for symbol, chunks in snapshot.items():
        bars = price.read_symbol_bars(chunks, symbol, end=bounds.index[-1].date())
        gaps[symbol] = overnight(bars, bounds)
    gaps = pd.DataFrame(gaps, index=bounds.index)
    daily = pd.read_parquet(DENSE, columns=KEYS + [f"target_{b}_t1_{c}" for b in BENCHMARKS
                                                   for c in target.COMPONENTS])
    dense = pd.concat([sector_history(daily, s, gaps) for s in sectors], ignore_index=True)
    panel = pd.read_parquet(PANEL, columns=KEYS + ["asof_session"] + [
        f"{b}_rth_rc_{label}" for b in BENCHMARKS for label in ("d", "w", "m")])
    result = panel[KEYS].merge(dense, on=KEYS, how="left", validate="one_to_one")
    overlaps, coverage = verify(panel, result, bounds.index)
    common.atomic_parquet(OUTPUT, result)
    common.atomic_text(ROOT / "coverage.csv", coverage.to_csv(index=False, lineterminator="\n", float_format="%.6f"))
    common.atomic_json(ROOT / "audit.json", {
        "sha256": {p.as_posix(): price.sha256_file(p) for p in [calendar, config, DENSE, PANEL, OUTPUT]},
        "bar_sha256": {chunk.csv_path.as_posix(): chunk.csv_sha256 for group in snapshot.values() for chunk in group},
        "regular_overlap": overlaps, "earliest": str(panel.forecast_date.min().date()),
        "latest": str(panel.forecast_date.max().date()), "rows": len(result),
        "rows_at_previous_official_session": len(panel), "dense_sessions": len(gaps),
        "bar_symbols": len(gaps.columns), "feature_count": result.shape[1] - len(KEYS)})
    print(OUTPUT, result.shape)
    print(coverage.loc[coverage["sample"].eq("study")].to_string(index=False))


if __name__ == "__main__":
    main()
