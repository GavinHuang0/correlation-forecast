"""Net five-session stock holdings and ETF hedges at each open and close."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_execution import HOLDING_SESSIONS, _check_calendar


_DAY = ["fold", "trade_date"]
_ASSET = [*_DAY, "symbol"]
_PATH = ["fold", "forecast_date", "stock", "benchmark"]
_UNITS = ["stock_units", "day_etf_units", "night_etf_units"]
_DAILY = [
    "gross_exposure", "max_abs_weight", "turnover", "gross_return",
    "intraday_return", "overnight_return", "short_dollar_days", "etf_turnover",
]
_POSITION = [
    *_ASSET, "open", "close", "day_units", "night_units", "trade_open",
    "trade_close", "weight", "close_weight", "overnight_return", "intraday_return",
    "gross_return", "turnover", "short_dollar_days", "etf_turnover",
]


def _net_units(pairs, paths, sessions, days):
    """Expand both sides on the official calendar, then net all cohorts in shares."""
    identifiers = ["fold", "forecast_date", "benchmark"]
    legs = pd.concat([
        pairs[identifiers].assign(stock=pairs["long"], size=pairs.entry_weight),
        pairs[identifiers].assign(stock=pairs["short"], size=-pairs.entry_weight),
    ], ignore_index=True)
    if legs.duplicated(_PATH).any() or legs.stock.isin(legs.benchmark).any():
        raise ValueError("Duplicate stock leg or stock and ETF symbols overlap")
    starts = sessions.get_indexer(legs.forecast_date)
    if (starts < 0).any() or (starts + HOLDING_SESSIONS > len(sessions)).any():
        raise ValueError("Incomplete holding calendar")
    offsets = np.arange(HOLDING_SESSIONS)
    expanded = legs.loc[legs.index.repeat(HOLDING_SESSIONS)].reset_index(drop=True)
    expanded["trade_date"] = sessions.take((starts[:, None] + offsets).ravel())
    assigned = days.set_index("trade_date").fold.reindex(expanded.trade_date)
    if assigned.isna().any() or not np.array_equal(assigned.to_numpy(), expanded.fold.to_numpy()):
        raise ValueError("Holding crosses a fold boundary or falls outside the evaluation dates")

    keys = [*_PATH, "trade_date"]
    path = expanded.merge(paths[keys + _UNITS], on=keys, how="left", validate="one_to_one")
    if not np.isfinite(path[_UNITS].to_numpy(float)).all():
        raise ValueError("Missing or nonfinite holding path")
    stock_units = path.stock_units.to_numpy().reshape(len(legs), HOLDING_SESSIONS)
    if (stock_units <= 0).any() or (stock_units != stock_units[:, :1]).any():
        raise ValueError("Stock shares must be positive and fixed for all five sessions")
    exit_day = np.tile(offsets == HOLDING_SESSIONS - 1, len(legs))
    if path.night_etf_units[exit_day].ne(0).any():
        raise ValueError("ETF shares must be zero after the exit close")
    stock = path.stock_units * path["size"]
    stocks = path[_DAY].assign(
        symbol=path.stock, day_units=stock, night_units=stock.where(~exit_day, 0.0)
    )
    hedges = path[_DAY].assign(
        symbol=path.benchmark, day_units=path.day_etf_units * path["size"],
        night_units=path.night_etf_units * path["size"],
    )
    return pd.concat([stocks, hedges], ignore_index=True).groupby(
        _ASSET, as_index=False, observed=True, sort=True
    )[["day_units", "night_units"]].sum()


def execute(
    pairs: pd.DataFrame,
    panel_paths: pd.DataFrame,
    prices: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    calendar: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mark one book in units of initial reference capital, before trading and borrow fees.

    Each path is for one dollar long the stock. The short leg reverses both
    stock and hedge. Open and close trades are separately netted by symbol.
    A prior close position earns the next gap, even if closed at the open.
    """
    days = _check_calendar(calendar, sessions)
    if not pairs.empty:
        keys = ["fold", "forecast_date", "sector", "benchmark", "long", "short", "entry_weight"]
        pairs = pairs[keys]
        if pairs.isna().any().any() or not np.isfinite(pairs.entry_weight.to_numpy(float)).all():
            raise ValueError("Missing pair data or nonfinite entry weight")
        if (pairs.entry_weight < 0).any() or pairs.duplicated(keys[:3]).any():
            raise ValueError("Negative entry weight or duplicate sector-date")
        pairs = pairs[pairs.entry_weight.gt(0)]
    if pairs.empty:
        days[_DAILY] = 0.0
        return days, pd.DataFrame(columns=_POSITION)

    net = _net_units(pairs, panel_paths, sessions, days)
    pos = net.merge(
        prices[["trade_date", "symbol", "open", "close"]],
        on=["trade_date", "symbol"], how="left", validate="many_to_one"
    )
    marks = pos[["open", "close"]].to_numpy(float)
    if not np.isfinite(marks).all() or (marks <= 0).any():
        raise ValueError("Missing or invalid prices during a holding window")
    # Each active path contains consecutive official sessions and ends flat.
    # Consequently a gap between paths always has zero shares to carry.
    lag = pos.groupby(["fold", "symbol"], observed=True, sort=False)
    prior = lag.night_units.shift(fill_value=0.0)
    pos["trade_open"] = (pos.day_units - prior) * pos.open
    pos["trade_close"] = (pos.night_units - pos.day_units) * pos.close
    pos["weight"] = pos.day_units * pos.open
    pos["close_weight"] = pos.night_units * pos.close
    pos["overnight_return"] = prior * (pos.open - lag.close.shift(fill_value=0.0))
    pos["intraday_return"] = pos.day_units * (pos.close - pos.open)
    pos["gross_return"] = pos.overnight_return + pos.intraday_return
    pos["turnover"] = pos.trade_open.abs() + pos.trade_close.abs()
    pos["etf_turnover"] = pos.turnover.where(pos.symbol.isin(pairs.benchmark), 0.0)
    elapsed = np.diff(sessions.to_numpy(dtype="datetime64[D]")).astype(int)
    nights = np.append(elapsed, 0)[sessions.get_indexer(pos.trade_date)]
    pos["short_dollar_days"] = (-pos.close_weight).clip(lower=0) * nights

    totals = pos.assign(exposure=pos.weight.abs()).groupby(
        _DAY, as_index=False, observed=True
    ).agg(
        gross_exposure=("exposure", "sum"), max_abs_weight=("exposure", "max"),
        **{name: (name, "sum") for name in _DAILY[2:]},
    )
    daily = days.merge(totals, on=_DAY, how="left", validate="one_to_one")
    daily[_DAILY] = daily[_DAILY].fillna(0.0)
    return daily, pos[_POSITION]
