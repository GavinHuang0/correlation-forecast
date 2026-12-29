"""Uniform stock selection within a fixed schedule of sector allocations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_execution import HOLDING_SESSIONS, _check_calendar


KEYS = ["fold", "forecast_date", "sector"]
NAMES = 6


def _population(universe):
    fields = [*KEYS, "benchmark", "stock", "rolling_beta"]
    ordered = universe[fields].sort_values([*KEYS, "stock"], ignore_index=True)
    if (ordered.empty or ordered.isna().any().any()
            or not np.isfinite(ordered.rolling_beta.to_numpy(float)).all()
            or ordered.duplicated([*KEYS, "stock"]).any()):
        raise ValueError("Missing or duplicate eligible stock or invalid beta")
    grouped = ordered.groupby(KEYS, observed=True)
    if not grouped.size().eq(NAMES).all() or not grouped.benchmark.nunique().eq(1).all():
        raise ValueError("Expected six eligible stocks and one ETF per sector and date")
    if ordered.stock.isin(ordered.benchmark).any():
        raise ValueError("Stock and ETF names overlap")
    return ordered


def _permuted_codes(ordered, groups, template, count, rng):
    """Supplementary control. Relabel each sector once per path to preserve repeated picks."""
    if not ordered.groupby("sector").stock.nunique().eq(NAMES).all():
        raise ValueError("Relabeling requires a stable set of stocks per sector")
    key = list(groups.columns)
    model = groups.merge(template[key + ["long", "short"]], on=key, how="left", validate="one_to_one")
    names = ordered.stock.to_numpy().reshape(-1, NAMES)
    sector, sectors = pd.factorize(groups.sector, sort=True)
    shape = (count, len(sectors), NAMES)
    permutations = rng.permuted(np.broadcast_to(np.arange(NAMES, dtype=np.uint8), shape), axis=2)

    def relabel(leg):
        matches = names == model[leg].to_numpy()[:, None]
        if not matches.any(axis=1).all():
            raise ValueError("Missing template stock")
        return permutations[:, sector, matches.argmax(axis=1)]

    long, short = relabel("long"), relabel("short")
    if (long == short).any():
        raise ValueError("Template legs must be distinct")
    return long * (NAMES - 1) + short - (short > long)


def _codes(ordered, settings, template=None):
    count = settings["paths"]
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("Expected a positive number of paths")
    groups = ordered.iloc[::NAMES][[*KEYS, "benchmark"]].reset_index(drop=True)
    rng = np.random.default_rng(settings["seed"])
    if template is not None:
        return groups, _permuted_codes(ordered, groups, template, count, rng)
    codes = rng.integers(NAMES * (NAMES - 1), size=(count, len(groups)), dtype=np.uint8)
    return groups, codes


def draw_codes(universe, settings):
    """Return canonical group keys and uniform directed pair codes [path, group]."""
    return _codes(_population(universe), settings)


def _slots(codes):
    # Alphabetical long slot, then a uniform pick among the five remaining names.
    long, short = np.divmod(codes, NAMES - 1)
    return long, short + (short >= long)


def _prepare(universe, schedule, settings, template=None):
    ordered = _population(universe)
    groups, codes = _codes(ordered, settings, template)
    # Draw on the entire universe first. A sector shared by different schedules
    # therefore gets the same pair on a given date and path.
    fields = [*KEYS, "benchmark", "budget"]
    chosen = schedule[fields].sort_values(["forecast_date", "sector"], ignore_index=True)
    if (chosen[fields].isna().any().any() or chosen.duplicated(KEYS).any()
            or not np.isfinite(chosen.budget.to_numpy(float)).all() or chosen.budget.lt(0).any()):
        raise ValueError("Invalid sector schedule or budget")
    index = pd.MultiIndex.from_frame(groups).get_indexer(pd.MultiIndex.from_frame(chosen[groups.columns]))
    if (index < 0).any():
        raise ValueError("Schedule does not match eligible sectors and ETFs")
    names = ordered.stock.to_numpy().reshape(-1, NAMES)[index]
    betas = ordered.rolling_beta.to_numpy(float).reshape(-1, NAMES)[index]
    return chosen, names, betas, codes[:, index]


def draw_path(universe, schedule, settings, index=0, *, template=None):
    """Expose one simulation's selected stocks and hedge for independent replay."""
    pairs, names, betas, codes = _prepare(universe, schedule, settings, template)
    rows = np.arange(len(pairs))
    long, short = _slots(codes[index])
    hedge = betas[rows, short] - betas[rows, long]
    return pairs.assign(long=names[rows, long], short=names[rows, short], hedge=hedge,
                        entry_weight=pairs.budget / (2 + np.abs(hedge)))


def _quotes(pairs, names, prices, days):
    dates = pd.DatetimeIndex(days.trade_date)
    starts = dates.get_indexer(pairs.forecast_date)
    if (starts < 0).any() or (starts + HOLDING_SESSIONS > len(days)).any():
        raise ValueError("Entry outside evaluation dates or incomplete holding window")
    windows = starts[:, None] + np.arange(HOLDING_SESSIONS)
    if (days.fold.to_numpy()[windows] != pairs.fold.to_numpy()[:, None]).any():
        raise ValueError("Holding window crosses a fold boundary")
    stocks = pd.Index(pd.unique(names.ravel()))
    etfs = pd.Index(pairs.benchmark.unique())
    symbols = stocks.append(etfs)
    assets = stocks.get_indexer(names.ravel()).reshape(names.shape)
    hedges = symbols.get_indexer(pairs.benchmark)
    marks = prices.pivot(index="trade_date", columns="symbol", values=["open", "close"])
    levels = np.stack([marks[field].reindex(index=dates, columns=symbols).to_numpy(float)
                       for field in ("open", "close")])
    # A price gap in a scheduled name invalidates the comparison. Do not filter
    # the draw by the availability of future prices.
    held = np.column_stack([assets, hedges])
    quotes = levels[:, windows[:, :, None], held[:, None, :]]
    if not np.isfinite(quotes).all() or (quotes <= 0.).any():
        raise ValueError("Missing or invalid holding-window price")
    levels[~np.isfinite(levels)] = 0.  # inactive symbols in partial coverage
    offsets = np.searchsorted(starts, np.arange(len(days) + 1))
    return levels, assets, hedges, len(stocks), offsets


def simulate(universe, schedule, prices, sessions, calendar, cfg, settings, *, template=None):
    """Mark separately costed stock/ETF portfolios in [path, evaluation day] arrays."""
    pairs, names, betas, codes = _prepare(universe, schedule, settings, template)
    days = _check_calendar(calendar, sessions)
    n = len(codes)
    fields = ["intraday_return", "overnight_return", "gross_exposure", "max_abs_weight",
              "turnover", "etf_turnover", "short_dollar_days"]
    result = {k: np.zeros((len(days), n)) for k in fields}
    if len(pairs):
        levels, assets, hedges, nstocks, offsets = _quotes(pairs, names, prices, days)
        opens, closes = levels
        elapsed = np.diff(sessions.to_numpy(dtype="datetime64[D]")).astype(int)
        nights = np.r_[elapsed, 0][sessions.get_indexer(days.trade_date)]
        budgets = pairs.budget.to_numpy(float)
        path = np.arange(n)
        shares = np.zeros((HOLDING_SESSIONS, opens.shape[1], n))
        for i, (op, cl) in enumerate(zip(opens, closes)):
            prior = shares.sum(axis=0)
            entry = shares[i % HOLDING_SESSIONS]
            exiting = shares[(i + 1) % HOLDING_SESSIONS]
            start, end = offsets[i:i+2]
            if start < end:
                rows = np.arange(start, end)[:, None]
                long, short = _slots(codes[:, start:end].T)
                h = betas[rows, short] - betas[rows, long]
                w = budgets[rows] / (2 + np.abs(h))
                left, right, etf = assets[rows, long], assets[rows, short], hedges[start:end]
                np.add.at(entry, (left, path), w / op[left])
                np.add.at(entry, (right, path), -w / op[right])
                np.add.at(entry, etf, h * w / op[etf, None])
            # Net by symbol within each auction. An expiring cohort earns the
            # last day move and carries no shares through the following night.
            held = prior + entry
            exposure = np.abs(held) * op[:, None]
            trades = np.abs(entry) * op[:, None] + np.abs(exiting) * cl[:, None]
            result["gross_exposure"][i] = exposure.sum(axis=0)
            result["max_abs_weight"][i] = exposure.max(axis=0)
            result["turnover"][i] = trades.sum(axis=0)
            result["etf_turnover"][i] = trades[nstocks:].sum(axis=0)
            result["intraday_return"][i] = (held * (cl - op)[:, None]).sum(axis=0)
            if i:
                result["overnight_return"][i] = (prior * (op - closes[i-1])[:, None]).sum(axis=0)
            shorts = np.maximum(exiting - held, 0.) * cl[:, None]
            result["short_dollar_days"][i] = shorts.sum(axis=0) * nights[i]
            exiting.fill(0.)

    costs = cfg["screen"]
    result["gross_return"] = result["intraday_return"] + result["overnight_return"]
    result["trading_cost"] = result["turnover"] * costs["cost_bps_per_side"] / 10000
    result["borrow_cost"] = result["short_dollar_days"] * costs["borrow_rate"] / 365
    result["net_return"] = result["gross_return"] - result["trading_cost"] - result["borrow_cost"]
    return {key: values.T for key, values in result.items()}
