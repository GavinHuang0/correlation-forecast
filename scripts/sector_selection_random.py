"""Parallel fixed-share accounting for sector-selection control portfolios."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_execution import HOLDING_SESSIONS, _check_calendar


def _orders(pairs, prices, sessions, days):
    """Index each stock/ETF leg and validate prices only on its holding dates."""
    keys = ["fold", "forecast_date", "sector", "long", "short", "benchmark", "hedge"]
    if pairs[keys].isna().any().any() or pairs.duplicated(keys[:3]).any():
        raise ValueError("Missing pair fields or duplicate sector-date")
    if pairs.long.eq(pairs.short).any() or not np.isfinite(pairs.hedge.to_numpy(float)).all():
        raise ValueError("Invalid stock pair or hedge")
    stocks = pd.Index(pd.concat([pairs.long, pairs.short]).unique())
    etfs = pd.Index(pairs.benchmark.unique())
    if stocks.intersection(etfs).size:
        raise ValueError("Stock and ETF symbols overlap")
    symbols = stocks.append(etfs)
    dates = pd.DatetimeIndex(days.trade_date)
    starts = dates.get_indexer(pairs.forecast_date)
    if (starts < 0).any() or (starts + HOLDING_SESSIONS > len(days)).any():
        raise ValueError("Incomplete holding window")
    windows = starts[:, None] + np.arange(HOLDING_SESSIONS)
    official = sessions.get_indexer(dates)
    if ((days.fold.to_numpy()[windows] != pairs.fold.to_numpy()[:, None]).any()
            or (np.diff(official[windows], axis=1) != 1).any()):
        raise ValueError("Holding window crosses a fold boundary or omits a session")

    marks = prices.pivot(index="trade_date", columns="symbol", values=["open", "close"])
    levels = np.stack([
        marks[field].reindex(index=dates, columns=symbols).to_numpy(float)
        for field in ("open", "close")
    ])
    leg = np.tile(np.arange(len(pairs)), 3)
    asset = symbols.get_indexer(pd.concat([pairs.long, pairs.short, pairs.benchmark]))
    held = levels[:, windows[leg], asset[:, None]]
    if not np.isfinite(held).all() or (held <= 0.).any():
        raise ValueError("Missing or invalid price within holding window")
    # Inactive symbols may lack quotes in the early, partial-universe period.
    levels[~np.isfinite(levels)] = 0.
    signs = np.r_[np.ones(len(pairs)), -np.ones(len(pairs)), pairs.hedge.to_numpy(float)]
    units = signs / levels[0, starts[leg], asset]
    order = np.argsort(starts[leg], kind="stable")
    offsets = np.searchsorted(starts[leg][order], np.arange(len(days) + 1))
    return levels, len(stocks), leg[order], asset[order], units[order], offsets


def simulate(pairs, weights, prices, sessions, calendar, cfg):
    """Return daily arrays indexed by [path, chronological evaluation date].

    Each weights column corresponds to one row of pairs in physical order.
    It gives the initial dollar allocation to each stock, with zero for a
    skipped opportunity. Random selection happens upstream. All paths use
    the same stock names and fixed hedge ratio for each candidate pair.
    """
    days = _check_calendar(calendar, sessions)
    weights = np.asarray(weights, dtype=float)
    if (weights.ndim != 2 or weights.shape[1] != len(pairs) or not len(weights)
            or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError("Expected nonnegative finite weights for every path and pair")
    fields = ["intraday_return", "overnight_return", "turnover", "etf_turnover",
              "short_dollar_days", "gross_exposure", "max_abs_weight"]
    result = {key: np.zeros((len(days), len(weights))) for key in fields}
    if len(pairs):
        levels, nstocks, leg, asset, units, offsets = _orders(pairs, prices, sessions, days)
        opens, closes = levels[..., None]
        elapsed = np.diff(sessions.to_numpy(dtype="datetime64[D]")).astype(int)
        nights = np.r_[elapsed, 0][sessions.get_indexer(days.trade_date)]
        # Only five cohorts need be kept at a time. Re-sum surviving cohorts
        # each morning to avoid floating-point drift across closed positions.
        shares = np.zeros((HOLDING_SESSIONS, opens.shape[1], len(weights)))
        for i, (op, cl) in enumerate(zip(opens, closes)):
            prior = shares.sum(axis=0)
            entry = shares[i % HOLDING_SESSIONS]
            exit_shares = shares[(i + 1) % HOLDING_SESSIONS]
            part = slice(offsets[i], offsets[i + 1])
            np.add.at(entry, asset[part], units[part, None] * weights[:, leg[part]].T)
            held = prior + entry
            value = np.abs(held) * op
            trades = np.abs(entry) * op + np.abs(exit_shares) * cl
            result["gross_exposure"][i] = value.sum(axis=0)
            result["max_abs_weight"][i] = value.max(axis=0)
            result["turnover"][i] = trades.sum(axis=0)
            result["etf_turnover"][i] = trades[nstocks:].sum(axis=0)
            result["intraday_return"][i] = (held * (cl - op)).sum(axis=0)
            if i:
                result["overnight_return"][i] = (prior * (op - closes[i - 1])).sum(axis=0)
            short_value = np.maximum(exit_shares - held, 0.) * cl
            result["short_dollar_days"][i] = short_value.sum(axis=0) * nights[i]
            exit_shares.fill(0.)

    costs = cfg["screen"]
    result["gross_return"] = result["intraday_return"] + result["overnight_return"]
    result["trading_cost"] = result["turnover"] * costs["cost_bps_per_side"] / 10000
    result["borrow_cost"] = result["short_dollar_days"] * costs["borrow_rate"] / 365
    result["net_return"] = result["gross_return"] - result["trading_cost"] - result["borrow_cost"]
    return {field: values.T for field, values in result.items()}
