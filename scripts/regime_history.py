"""Market and sector co-movement from aligned prior regular-session bars."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.transfer_history import DENSE, common, price, target

ROOT = Path("experiments/forecast_transfer/regimes/history")
OUTPUT = Path("outputs/forecast_transfer/regimes/history.parquet")
START = "2022-11-01"
WINDOWS = (5, 21)
KEYS = ["forecast_date", "sector", "stock"]
METRICS = ("pc", "mean", "sd")


def schedule(records):
    """Every regular interval start, with early closes and Eastern DST observed."""
    dates, starts, ends = zip(*records)
    sessions = pd.DatetimeIndex(dates, name="forecast_date")
    if not sessions.is_monotonic_increasing or not sessions.is_unique:
        raise ValueError("Invalid sessions")
    times = [pd.date_range(f"{d} {a}", f"{d} {b}", freq="15min", inclusive="left",
                           tz="America/New_York") for d, a, b in records]
    stamps = pd.DatetimeIndex(np.concatenate([t.tz_convert("UTC").tz_localize(None).values
                                              for t in times])).tz_localize("UTC")
    return sessions, stamps, np.array([len(t) for t in times])


def intraday(bars, stamps, counts):
    """Stock log returns on the common schedule. Each opening bar starts afresh."""
    x = bars.set_index("timestamp_utc").reindex(stamps)
    if x[["open", "close"]].isna().any().any():
        raise ValueError(f"Missing regular bar at {x.index[x.open.isna() | x.close.isna()][0]}")
    first = np.r_[0, np.cumsum(counts)[:-1]]
    logs = np.log(x.close.to_numpy())
    changes = np.diff(logs, prepend=0.)
    changes[first] = np.log(x.close.to_numpy()[first] / x.open.to_numpy()[first])
    return changes


def moments(values, counts):
    """Daily realized cross-products on identical timestamps for every member."""
    if len(values) != sum(counts) or not np.isfinite(values).all() or (counts <= 0).any():
        raise ValueError("Invalid aligned series")
    chunks = np.split(values, np.cumsum(counts)[:-1])
    return np.stack([part.T @ part for part in chunks])


def measures(products):
    """First eigenvalue share, distinct-pair mean and population standard deviation."""
    diagonal = np.diagonal(products, axis1=-2, axis2=-1)
    if (diagonal <= 0).any() or not np.isfinite(products).all():
        raise ValueError("Invalid variance or cross-product")
    sigma = np.sqrt(diagonal)
    corr = products / (sigma[:, :, None] * sigma[:, None, :])
    n = corr.shape[-1]
    i, j = np.triu_indices(n, k=1)
    pairs = corr[:, i, j]
    share = np.linalg.eigvalsh(corr)[:, -1] / n
    return np.column_stack([share, pairs.mean(axis=1), pairs.std(axis=1)])


def build(products, dates, origins, groups, symbols):
    """For each forecast, sum only the previous k official sessions' products."""
    ix = dates.get_indexer(origins)
    if (ix < max(WINDOWS)).any() or len(products) < ix.max():
        raise ValueError("Incomplete prior sessions")
    frames = []
    for n in WINDOWS:
        sums = np.stack([products[i-n:i].sum(axis=0) for i in ix])
        market = measures(sums)
        sectors = []
        for group in groups:
            members = [symbols.index(ticker) for ticker in group.stocks]
            within = measures(sums[:, members][:, :, members])
            out = {"forecast_date": origins, "sector": group.name}
            for prefix, data in (("m", market), ("s", within)):
                out.update({f"{prefix}_{name}{n}": data[:, k] for k, name in enumerate(METRICS)})
            sectors.append(pd.DataFrame(out))
        frames.append(pd.concat(sectors, ignore_index=True))
    summary = frames[0].merge(frames[1], on=KEYS[:2], validate="one_to_one")
    stocks = pd.DataFrame([(g.name, ticker) for g in groups for ticker in g.stocks], columns=KEYS[1:])
    result = summary.merge(stocks, on="sector").sort_values(KEYS).reset_index(drop=True)
    return result[KEYS + [c for c in result if c not in KEYS]]


def main():
    calendar, config = target.DEFAULT_CALENDAR, target.DEFAULT_CONFIG
    groups = price.load_sectors(config)
    symbols = sorted(ticker for g in groups for ticker in g.stocks)
    records = price.load_calendar_records(calendar)
    start = [d for d, _, _ in records].index(START) - max(WINDOWS)
    prior, stamps, counts = schedule(records[start:-1])
    sessions = prior.append(pd.DatetimeIndex([records[-1][0]]))
    origins = sessions[max(WINDOWS):]
    snapshot = price.snapshot_completed_chunks(target.DEFAULT_REGULAR_DIR, symbols, verify_hashes=True,
                                               build_calendar_path=calendar)
    chunks = {s: [chunk for chunk in snapshot[s] if chunk.csv_path.name[:4] >= str(prior[0].year)]
              for s in symbols}
    returns = np.column_stack([intraday(price.read_symbol_bars(chunks[s], s, end=prior[-1].date()), stamps, counts)
                               for s in symbols])
    products = moments(returns, counts)
    # Audit only. The forecast features above depend solely on stock bars.
    var = "target_etf_t1_stock_realized_variance"
    archived = pd.read_parquet(DENSE, columns=["stock", "forecast_date", var]).pivot(
        index="forecast_date", columns="stock", values=var).loc[prior, symbols].to_numpy()
    computed = np.diagonal(products, axis1=-2, axis2=-1)
    np.testing.assert_allclose(archived, computed, rtol=1e-9, atol=1e-13)
    result = build(products, sessions, origins, groups, symbols)
    if result.duplicated(KEYS).any() or not result.groupby("forecast_date").size().eq(30).all():
        raise ValueError("Unexpected cross-section")
    if not np.isfinite(result.drop(columns=KEYS).to_numpy()).all():
        raise ValueError("Coverage failure")
    common.atomic_parquet(OUTPUT, result)
    audit = dict(rows=len(result), symbols=len(symbols), forecasts=len(origins),
                 first_forecast=str(origins[0].date()), last_forecast=str(origins[-1].date()),
                 source_sessions=len(prior), source_start=str(prior[0].date()), source_end=str(prior[-1].date()),
                 aligned_intervals=len(stamps), expected_bars=len(stamps)*len(symbols),
                 missing_bars=0, missing_features=int(result.isna().sum().sum()),
                 short_sessions=int((counts < 26).sum()),
                 audited_stock_variances=int(computed.size),
                 max_variance_difference=float(np.max(np.abs(computed-archived))),
                 sha256={p.as_posix(): price.sha256_file(p) for p in [DENSE, calendar, config, OUTPUT]},
                 bar_sha256={ch.csv_path.as_posix(): ch.csv_sha256 for s in symbols for ch in chunks[s]})
    common.atomic_json(ROOT / "audit.json", audit)
    print({k: v for k, v in audit.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
