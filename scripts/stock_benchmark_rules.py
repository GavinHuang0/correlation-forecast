"""Pre-open benchmark stock choices and fixed sector budgets for experiment 9."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_rank import GROUP, KEYS, _ordered


SLOT = [*GROUP, "benchmark"]
SIGNALS = {"five": "recent_spread", "twenty": "longer_spread", "intraday": "intraday_spread"}


def signals(universe, prices, sessions, settings):
    """Use completed windows only. Keep current lagged beta fixed for past and future."""
    if not sessions.is_unique or not sessions.is_monotonic_increasing or sessions.hasnans:
        raise ValueError("Invalid official sessions")
    frame = _ordered(universe[KEYS + ["rolling_beta", "asof_session", "return_divergence"]])
    if frame.isna().any().any() or not frame.groupby(GROUP).benchmark.nunique().eq(1).all():
        raise ValueError("Invalid eligible universe")
    positions = sessions.get_indexer(frame.forecast_date)
    if (positions < 1).any() or not np.array_equal(sessions.take(positions - 1), frame.asof_session):
        raise ValueError("Forecast information must end on the previous session")
    marks = prices.pivot(index="trade_date", columns="symbol", values=["open", "close"])
    marks = marks.reindex(sessions)
    opens, closes = marks["open"], marks["close"]

    def trailing(symbols, window):
        index = opens.columns.get_indexer(symbols)
        if window < 1 or (positions < window).any() or (index < 0).any():
            raise ValueError("Insufficient price history")
        first = opens.to_numpy(float)[positions - window, index]
        last = closes.to_numpy(float)[positions - 1, index]
        if any(not np.isfinite(mark).all() or (mark <= 0.).any() for mark in (first, last)):
            raise ValueError("Missing or nonpositive lagged endpoint")
        return last / first - 1.

    for key, field in (("main", "recent_spread"), ("additional", "longer_spread")):
        lookback = settings[key]
        frame[field] = (trailing(frame.stock, lookback)
                        - frame.rolling_beta * trailing(frame.benchmark, lookback))
    # Legacy divergence is beta * ETF minus the stock, a reversal score.
    frame["intraday_spread"] = -frame.return_divergence
    return frame


def simple_pairs(frame, field):
    """Choose opposite ends once, so the two rules are exact opposites even at ties."""
    ordered = _ordered(frame)
    if not np.isfinite(ordered[field]).all():
        raise ValueError("Non-finite simple signal")
    groups = ordered.groupby(GROUP, sort=True)[field]
    winners = ordered.loc[groups.idxmax()].reset_index(drop=True)
    losers = ordered.loc[groups.idxmin()].reset_index(drop=True)
    if winners.stock.eq(losers.stock).any():
        raise ValueError("No cross-sectional signal for a scheduled sector")
    momentum = winners[SLOT].assign(long=winners.stock, short=losers.stock)
    return {"momentum": momentum, "reversal": momentum.assign(long=momentum.short, short=momentum.long)}


def schedules(pairs, unit):
    """Freeze the v6 budgets by sector, independently of the picker being tested."""
    bases = {}
    for model in "AB":
        book = pairs[pairs.model.eq(model)].sort_values(GROUP, ignore_index=True)
        if book.empty or book.duplicated(GROUP).any():
            raise ValueError("Missing or duplicate archived sectors")
        counts = book.groupby(["fold", "forecast_date"]).sector.transform("size")
        slots = counts.clip(upper=3)
        keep = book.rank_net.le(slots)
        if not np.array_equal(keep, book.size_net.gt(0)):
            raise ValueError("Saved selection differs from top-three ranks")
        amount = unit * counts / slots
        np.testing.assert_allclose(book.size_net * book.gross_factor, amount.where(keep, 0.),
                                   rtol=0., atol=1e-14)
        budget = book[SLOT].assign(budget=amount).loc[keep].reset_index(drop=True)
        bases[model + "_sectors"] = budget
        every = book[SLOT].assign(budget=unit)
        if "all" in bases:
            pd.testing.assert_frame_equal(bases["all"], every)
        bases["all"] = every
    by = ["fold", "forecast_date"]
    target = bases["all"].groupby(by).budget.sum()
    for schedule in bases.values():
        pd.testing.assert_series_equal(schedule.groupby(by).budget.sum(), target,
                                       check_exact=False, rtol=0., atol=1e-14)
    return bases


def size(schedule, pairs, universe):
    """Recompute both leg betas and ETF size for each replacement stock pair."""
    if schedule.duplicated(GROUP).any() or schedule.empty:
        raise ValueError("Invalid schedule")
    trades = schedule.merge(pairs[SLOT + ["long", "short"]], on=SLOT, how="left",
                            validate="one_to_one")
    if (trades.isna().any().any() or trades.long.eq(trades.short).any()
            or not np.isfinite(trades.budget).all() or trades.budget.le(0.).any()):
        raise ValueError("Incomplete scheduled pair or invalid allocation")
    beta = universe.set_index(SLOT + ["stock"]).rolling_beta
    h = np.zeros(len(trades))
    for sign, leg in [(1, "short"), (-1, "long")]:
        index = pd.MultiIndex.from_frame(trades[SLOT + [leg]])
        h += sign * beta.reindex(index).to_numpy()
    if not np.isfinite(h).all():
        raise ValueError("Missing stock or lagged beta in scheduled sector")
    gross = 2 + np.abs(h)
    trades = trades.assign(hedge=h, gross_factor=gross, entry_weight=trades.budget / gross)
    np.testing.assert_allclose(trades.entry_weight * gross, trades.budget, rtol=0., atol=1e-14)
    return trades
