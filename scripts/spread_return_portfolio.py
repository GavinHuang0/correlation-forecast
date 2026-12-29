"""Regular-session portfolio evaluation for five-session spread forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd


HOLDING_SESSIONS = 5
STOCK_WEIGHT = 0.10
_SLEEVE = ["fold", "forecast_date", "model"]
_DAY = ["fold", "trade_date", "model"]
_PREDICTION_COLUMNS = _SLEEVE + [
    "stock", "sector", "benchmark", "rolling_beta", "predicted_return"
]


def _calendar(signals: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Retain idle sessions, including the four sessions after the last entry."""
    if sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Official sessions must be unique and increasing")
    starts = sessions.get_indexer(signals["forecast_date"])
    if (starts < 0).any():
        raise ValueError("Forecast date missing from official sessions")
    if starts.max() + HOLDING_SESSIONS > len(sessions):
        raise ValueError("A holding period extends beyond available sessions")

    dates = []
    for fold, group in signals.assign(start=starts).groupby("fold", observed=True):
        first = group["start"].min()
        stop = group["start"].max() + HOLDING_SESSIONS
        dates.append(pd.DataFrame({"fold": fold, "trade_date": sessions[first:stop]}))
    calendar = pd.concat(dates, ignore_index=True)
    if calendar["trade_date"].duplicated().any():
        raise ValueError("Overlapping evaluation folds or holding periods")
    return calendar.merge(signals[["fold", "model"]].drop_duplicates(), on="fold")


def _sleeves(signals: pd.DataFrame) -> pd.DataFrame:
    # Both idxmax and idxmin choose the first stock alphabetically on a tie.
    ordered = signals.sort_values("stock").reset_index(drop=True)
    groups = ordered.groupby(_SLEEVE + ["sector"], sort=False, observed=True)
    if (groups["benchmark"].nunique() != 1).any():
        raise ValueError("Multiple benchmark ETFs in a single sector")
    top = groups["predicted_return"].idxmax()
    bottom = groups["predicted_return"].idxmin()
    active = top.ne(bottom)  # All tied or only one stock means no trade.
    picks = pd.concat(
        [
            ordered.loc[top[active]].assign(weight=STOCK_WEIGHT),
            ordered.loc[bottom[active]].assign(weight=-STOCK_WEIGHT),
        ],
        ignore_index=True,
    )
    stocks = picks[_SLEEVE + ["stock", "weight"]].rename(columns={"stock": "symbol"})
    hedges = picks[_SLEEVE + ["benchmark"]].rename(columns={"benchmark": "symbol"})
    hedges["weight"] = -picks["rolling_beta"] * picks["weight"]
    legs = pd.concat([stocks, hedges], ignore_index=True)
    legs = (
        legs.groupby(_SLEEVE + ["symbol"], as_index=False, observed=True)["weight"]
        .sum()
    )
    # Net the ETF legs before scaling. Never lever up an undersubscribed sleeve.
    gross = legs.assign(size=legs["weight"].abs()).groupby(
        _SLEEVE, observed=True
    )["size"].transform("sum")
    legs["weight"] /= gross.clip(lower=1.0)
    return legs[legs["weight"].ne(0)]


def backtest(
    predictions: pd.DataFrame,
    daily_assets: pd.DataFrame,
    sessions: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return daily gross results and nonzero net positions for each model.

    The forecast date is the first of five regular sessions. One fifth of
    capital is allocated to each new sleeve. The portfolio is flat overnight,
    so cost at c basis points per side is turnover * c / 10_000 each day.
    """
    signals = predictions[_PREDICTION_COLUMNS].copy()
    if signals.empty or signals.isna().any().any():
        raise ValueError("Missing predictions or required signal inputs")
    if signals.duplicated(_SLEEVE + ["stock"]).any():
        raise ValueError("Duplicate stock forecasts")
    if not np.isfinite(signals[["predicted_return", "rolling_beta"]].to_numpy(float)).all():
        raise ValueError("Nonfinite predicted return or hedge beta")
    assets = daily_assets[["trade_date", "symbol", "rth_simple_return"]]
    if assets.duplicated(["trade_date", "symbol"]).any():
        raise ValueError("Duplicate asset returns")

    calendar = _calendar(signals, sessions)
    legs = _sleeves(signals)
    start = sessions.get_indexer(legs["forecast_date"])
    dates = sessions.take((start[:, None] + np.arange(HOLDING_SESSIONS)).ravel())
    expanded = legs.loc[legs.index.repeat(HOLDING_SESSIONS)].copy()
    expanded["trade_date"] = dates
    expanded["weight"] /= HOLDING_SESSIONS
    positions = expanded.groupby(
        _DAY + ["symbol"], as_index=False, observed=True
    )["weight"].sum()
    positions = positions[positions["weight"].ne(0)].reset_index(drop=True)

    traded = positions.merge(
        assets, on=["trade_date", "symbol"], how="left", validate="many_to_one"
    )
    if not np.isfinite(traded["rth_simple_return"].to_numpy(float)).all():
        raise ValueError("Missing or nonfinite returns for traded symbols")
    traded["exposure"] = traded["weight"].abs()
    traded["pnl"] = traded["weight"] * traded["rth_simple_return"]
    stats = traded.groupby(_DAY, as_index=False, observed=True).agg(
        gross_exposure=("exposure", "sum"),
        gross_return=("pnl", "sum"),
        max_abs_weight=("exposure", "max"),
    )
    daily = calendar.merge(stats, how="left", on=_DAY, validate="one_to_one")
    metrics = ["gross_exposure", "gross_return", "max_abs_weight"]
    daily[metrics] = daily[metrics].fillna(0.0)
    daily["turnover"] = 2 * daily["gross_exposure"]
    return (
        daily[_DAY + ["gross_exposure", "turnover", "gross_return", "max_abs_weight"]]
        .sort_values(_DAY)
        .reset_index(drop=True),
        positions,
    )
