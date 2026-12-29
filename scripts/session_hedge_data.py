"""Session-specific trailing betas and five-session stock/ETF hedge paths."""

from __future__ import annotations

import numpy as np
import pandas as pd


HORIZON = 5
WINDOW = 252
MIN_PAIRS = 126


def _beta(stock: pd.DataFrame, etf: pd.DataFrame) -> pd.DataFrame:
    """Estimate each beta on paired observations, ending before today's open."""
    paired = etf.where(stock.notna())
    covariance = stock.rolling(WINDOW, min_periods=MIN_PAIRS).cov(paired, pairwise=False)
    variance = paired.rolling(WINDOW, min_periods=MIN_PAIRS).var()
    return (covariance / variance.where(variance > 0)).clip(0., 3.).shift(1)


def _pair_quotes(
    prices: pd.DataFrame, sessions: pd.DatetimeIndex, pairs: pd.MultiIndex
) -> tuple[pd.DataFrame, ...]:
    """Construct dense daily arrays with one column per stock/ETF pair."""
    values = prices[["open", "close"]].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Missing or nonpositive price")
    wide = prices.pivot(index="trade_date", columns="symbol", values=["open", "close"])
    wide = wide.reindex(sessions)
    frames = []
    for symbols in (pairs.get_level_values("stock"), pairs.get_level_values("benchmark")):
        for field in ("open", "close"):
            marks = wide[field].reindex(columns=symbols)
            marks.columns = pd.RangeIndex(len(symbols))
            frames.append(marks)
    return tuple(frames)


def build(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    hedge: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a panel and long-side shares per initial dollar of stock.

    Daily estimates use the preceding official session as the last observation.
    The ETF position at the open covers that day's intraday move. The position
    set at the close covers the gap into the *next* official session. Gap features
    use strict windows and can be missing after a gap in the historical archive.
    """
    if hedge not in {"fixed", "daily", "session"}:
        raise ValueError(f"Unknown hedge: {hedge}")
    if sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Invalid official session calendar")
    if panel.empty or panel.duplicated(["forecast_date", "stock"]).any():
        raise ValueError("Expected unique stock-date forecasts")
    entry = sessions.get_indexer(panel.forecast_date)
    if (entry < 1).any() or (entry + HORIZON > len(sessions)).any():
        raise ValueError("Incomplete official holding window")
    dates = entry[:, None] + np.arange(HORIZON)
    for name, index in (("asof_session", entry - 1), ("end_date", dates[:, -1])):
        if name in panel and not np.array_equal(panel[name].to_numpy(), sessions.take(index).to_numpy()):
            raise ValueError(f"Incorrect session alignment for {name}")

    universe = pd.MultiIndex.from_frame(panel[["stock", "benchmark"]])
    pairs = universe.unique()
    column = pairs.get_indexer(universe)
    so, sc, eo, ec = _pair_quotes(prices, sessions, pairs)
    gaps = np.log(so / sc.shift(1))
    betas = {
        "day_beta": _beta(np.log(sc / so), np.log(ec / eo)),
        "gap_beta": _beta(gaps, np.log(eo / ec.shift(1))),
        "daily_beta": _beta(np.log(sc / sc.shift(1)), np.log(ec / ec.shift(1))),
    }
    lagged = gaps.shift(1)
    predictors = {
        **betas,
        "gap_lag1": lagged,
        "gap_5": lagged.rolling(5).sum(),
        "gap_vol21": lagged.rolling(21).std(ddof=1),
    }
    features = {k: v.to_numpy()[entry, column] for k, v in predictors.items()}

    def window(frame: pd.DataFrame) -> np.ndarray:
        marks = frame.to_numpy()[dates, column[:, None]]
        if not np.isfinite(marks).all():
            raise ValueError("Incomplete prices or beta history in holding window")
        return marks

    stock_open, stock_close = window(so), window(sc)
    etf_open, etf_close = window(eo), window(ec)
    units = 1 / stock_open[:, :1]
    if hedge == "fixed":
        initial = -panel.rolling_beta.to_numpy(float)[:, None] / etf_open[:, :1]
        day_units = np.broadcast_to(initial, dates.shape)
    else:
        day_beta = window(betas["daily_beta" if hedge == "daily" else "day_beta"])
        day_units = np.empty_like(day_beta)
        day_units[:, 0] = -day_beta[:, 0] / etf_open[:, 0]
        # Subsequent opening orders use the previous close for share sizing.
        day_units[:, 1:] = -day_beta[:, 1:] * units * stock_close[:, :-1] / etf_close[:, :-1]
    if hedge == "session":
        # The day's open is observable before submitting any closing trades.
        night_units = -window(betas["gap_beta"]) * units * stock_open / etf_open
    else:
        night_units = day_units.copy()
    night_units[:, -1] = 0.

    days = units * (stock_close - stock_open) + day_units * (etf_close - etf_open)
    nights = (units * (stock_open[:, 1:] - stock_close[:, :-1])
              + night_units[:, :-1] * (etf_open[:, 1:] - etf_close[:, :-1]))
    day_target, night_target = days.sum(axis=1), nights.sum(axis=1)
    actual = day_target + night_target
    if not np.isfinite(actual).all():
        raise ValueError("Nonfinite hedge P&L")
    result = panel.assign(**features, day_target=day_target, night_target=night_target,
                          actual_return=actual, end_date=sessions.take(dates[:, -1]))
    keys = ["fold", "forecast_date", "stock", "benchmark"]
    paths = panel[keys].iloc[np.arange(len(panel)).repeat(HORIZON)].reset_index(drop=True)
    paths["trade_date"] = sessions.take(dates.ravel())
    paths["stock_units"] = units.ravel().repeat(HORIZON)
    paths["day_etf_units"] = day_units.ravel()
    paths["night_etf_units"] = night_units.ravel()
    return result, paths
