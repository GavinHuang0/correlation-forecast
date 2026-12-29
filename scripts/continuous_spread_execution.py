"""Execute fixed-share, five-session spreads against adjusted open/close prices."""

from __future__ import annotations

import numpy as np
import pandas as pd


HOLDING_SESSIONS = 5
_DAY = ["fold", "trade_date"]
_ASSET = [*_DAY, "symbol"]
_METRICS = ["gross_return", "turnover", "short_dollar_days", "gross_exposure", "max_abs_weight"]
_DETAILS = [
    "open", "close", "trade_open", "trade_close", "weight", "close_weight",
    "overnight_return", "intraday_return", "gross_return", "turnover", "short_dollar_days",
]


def _check_calendar(calendar: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    if sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Official sessions must be unique and increasing")
    days = calendar[_DAY].sort_values("trade_date").reset_index(drop=True)
    if days.isna().any().any() or days.trade_date.duplicated().any():
        raise ValueError("Missing or overlapping evaluation dates")
    indices = sessions.get_indexer(days.trade_date)
    if (indices < 0).any():
        raise ValueError("Evaluation day missing from official sessions")
    for _, group in days.groupby("fold", observed=True):
        if not np.all(np.diff(indices[group.index]) == 1):
            raise ValueError("A fold omits an official session")
    return days


def execute(
    orders: pd.DataFrame,
    prices: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    calendar: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mark one strategy daily, retaining idle days and overnight gap P&L.

    Each signed order weight already includes the sleeve allocation. All
    notionals and gains use the same fixed reference capital. Shares stay
    constant from the opening trade through liquidation at the fifth close.
    Apply per-side costs to turnover and annual borrow / 365 to short_dollar_days.
    """
    days = _check_calendar(calendar, sessions)
    if not orders.empty:
        orders = orders[["fold", "forecast_date", "symbol", "weight"]]
        if orders.isna().any().any() or not np.isfinite(orders.weight.to_numpy(float)).all():
            raise ValueError("Missing or nonfinite order inputs")
        if orders.duplicated(["fold", "forecast_date", "symbol"]).any():
            raise ValueError("Duplicate orders for a symbol within a sleeve")
        orders = orders[orders.weight.ne(0)].reset_index(drop=True)
    if orders.empty:
        days[_METRICS] = 0.0
        return days, pd.DataFrame(columns=[*_ASSET, *_DETAILS])

    starts = sessions.get_indexer(orders.forecast_date)
    if (starts < 0).any() or (starts + HOLDING_SESSIONS > len(sessions)).any():
        raise ValueError("Incomplete official holding window")
    offsets = np.arange(HOLDING_SESSIONS)
    indices = (starts[:, None] + offsets).ravel()
    dates = sessions.take(indices)
    expanded = orders.loc[orders.index.repeat(HOLDING_SESSIONS), ["fold", "symbol"]]
    expanded = expanded.reset_index(drop=True)
    expanded["trade_date"] = dates
    assigned = days.set_index("trade_date").fold.reindex(dates)
    if assigned.isna().any() or not np.array_equal(assigned.to_numpy(), expanded.fold.to_numpy()):
        raise ValueError("Holding window crosses a fold boundary or falls outside evaluation")

    quotes = prices.set_index(["trade_date", "symbol"])[["open", "close"]]
    if not quotes.index.is_unique:
        raise ValueError("Duplicate symbol-date prices")
    keys = pd.MultiIndex.from_arrays([dates, expanded.symbol], names=quotes.index.names)
    levels = quotes.reindex(keys).to_numpy(float)
    if not np.isfinite(levels).all() or (levels <= 0).any():
        raise ValueError("Missing or invalid prices within a holding window")
    opens, closes = levels.T.reshape(2, len(orders), HOLDING_SESSIONS)
    shares = orders.weight.to_numpy(float)[:, None] / opens[:, :1]
    # The entry day contributes only its intraday move. An exiting sleeve earns
    # the final overnight gap and intraday move, then carries zero shares.
    gaps = np.zeros_like(opens)
    gaps[:, 1:] = opens[:, 1:] - closes[:, :-1]
    expanded["open"], expanded["close"] = levels.T
    expanded["overnight_return"] = (shares * gaps).ravel()
    expanded["weight"] = (shares * opens).ravel()
    at_close = shares * closes
    expanded["trade_open"] = np.where(offsets == 0, shares * opens, 0).ravel()
    expanded["trade_close"] = np.where(offsets == offsets[-1], -at_close, 0).ravel()
    expanded["close_weight"] = np.where(offsets == offsets[-1], 0, at_close).ravel()
    expanded["intraday_return"] = (shares * (closes - opens)).ravel()

    # Net the sleeves by asset before measuring exposure or borrowing. Open
    # and close are distinct executions even when their signed trades offset.
    values = ["overnight_return", "intraday_return", "weight", "close_weight",
              "trade_open", "trade_close"]
    pos = expanded.groupby(_ASSET, as_index=False, observed=True).agg(
        {"open": "first", "close": "first", **dict.fromkeys(values, "sum")}
    )
    pos["gross_return"] = pos.overnight_return + pos.intraday_return
    pos["turnover"] = pos.trade_open.abs() + pos.trade_close.abs()
    elapsed = np.diff(sessions.to_numpy(dtype="datetime64[D]")).astype(int)
    nights = np.append(elapsed, 0)[sessions.get_indexer(pos.trade_date)]
    pos["short_dollar_days"] = (-pos.close_weight).clip(lower=0) * nights
    totals = pos.assign(exposure=pos.weight.abs()).groupby(_DAY, as_index=False, observed=True).agg(
        gross_return=("gross_return", "sum"),
        turnover=("turnover", "sum"),
        short_dollar_days=("short_dollar_days", "sum"),
        gross_exposure=("exposure", "sum"),
        max_abs_weight=("exposure", "max"),
    )
    daily = days.merge(totals, how="left", on=_DAY, validate="one_to_one")
    daily[_METRICS] = daily[_METRICS].fillna(0.0)
    return daily, pos[[*_ASSET, *_DETAILS]]
