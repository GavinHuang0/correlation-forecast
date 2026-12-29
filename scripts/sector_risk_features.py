"""Lagged ETF volatility and five-session risk of each proposed fixed-share trade."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_execution import HOLDING_SESSIONS


def _sample_vol(values, minimum):
    """Keep an explicit count and avoid degrees-of-freedom warnings on thin histories."""
    count = np.isfinite(values).sum(axis=1)
    result = np.full(len(values), np.nan)
    good = count >= minimum
    if good.any():
        result[good] = np.nanstd(values[good], axis=1, ddof=1)
    return result, count


def build(pairs, prices, sessions, settings):
    """Measure risk through the close before each forecast, in unannualized units.

    Use today's proposed pair and hedge on all historical five-session windows.
    A missing endpoint excludes that observation without extending the lookback.
    """
    vol_days, windows = settings["vol_days"], settings["pair_windows"]
    min_vol, min_pair = settings["min_vol"], settings["min_pair"]
    if not (2 <= min_vol <= vol_days and 2 <= min_pair <= windows):
        raise ValueError("Invalid risk lookback or minimum observations")
    if sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Invalid official session calendar")
    entry = sessions.get_indexer(pairs.forecast_date)
    if (entry < 0).any():
        raise ValueError("Forecast date missing from calendar")
    h = pairs.hedge.to_numpy(float)
    gross = 2 + np.abs(h)
    if not np.isfinite(h).all() or not np.allclose(gross, pairs.gross_factor, rtol=0, atol=1e-12):
        raise ValueError("Invalid hedge or gross factor")

    marks = prices.pivot(index="trade_date", columns="symbol", values=["open", "close"])
    symbols = pd.Index(pd.concat([pairs.long, pairs.short, pairs.benchmark]).unique())
    if symbols.hasnans:
        raise ValueError("Missing trade symbol")

    def quotes(field):
        frame = marks[field].reindex(index=sessions, columns=symbols)
        return frame.where(np.isfinite(frame) & frame.gt(0))

    def history(returns, leg, length):
        # Use a single missing sentinel for all dates before the archive begins.
        data = np.vstack([np.full(len(symbols), np.nan), returns.to_numpy(float)])
        rows = np.maximum(0, entry[:, None] - np.arange(length - 1, -1, -1))
        return data[rows, symbols.get_indexer(leg)[:, None]]

    close = quotes("close")
    daily = close / close.shift(1) - 1
    etf = history(daily, pairs.benchmark, vol_days)
    sector_vol, vol_obs = _sample_vol(etf, min_vol)

    five = close / quotes("open").shift(HOLDING_SESSIONS - 1) - 1
    candidate = (history(five, pairs.long, windows) - history(five, pairs.short, windows)
                 + h[:, None] * history(five, pairs.benchmark, windows)) / gross[:, None]
    pair_vol, pair_obs = _sample_vol(candidate, min_pair)
    downside = np.full(len(pairs), np.nan)
    good = pair_obs >= min_pair
    if good.any():
        losses = np.minimum(candidate[good], 0.)
        downside[good] = np.sqrt(np.nanmean(losses**2, axis=1))
    return pairs.assign(sector_vol=sector_vol, hedge_burden=gross / 2, downside=downside,
                        pair_vol=pair_vol, vol_obs=vol_obs, pair_obs=pair_obs)
