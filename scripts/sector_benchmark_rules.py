"""Pre-open sector ranks using unchanged candidate stocks and fixed ETF hedges."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import continuous_spread_experiment as accounting
from scripts import sector_selection_draws as draws
from scripts import sector_selection_experiment as v5
from scripts import stock_benchmark_experiment as v9


KEYS = ["fold", "forecast_date", "sector"]
UNIT = .02
BUDGET = .1


def validate(pairs):
    """Return one model's frozen inventory in deterministic sector order."""
    x = pairs.sort_values(KEYS, ignore_index=True)
    if (x.empty or x.model.nunique() != 1 or x[KEYS].isna().any().any()
            or x.duplicated(["forecast_date", "sector"]).any() or x.long.eq(x.short).any()
            or not x.forecast_date.is_monotonic_increasing):
        raise ValueError("Expected one candidate per date and sector for a single model")
    if (x.sector.nunique() != 5 or x.benchmark.nunique() != 5
            or not x.groupby("sector").benchmark.nunique().eq(1).all()
            or not x.groupby(KEYS[:2]).size().eq(5).all()):
        raise ValueError("Every entry needs the same five eligible sectors")
    if not np.isfinite(x[["expected_net", "gross_factor", "hedge"]]).all().all():
        raise ValueError("Incomplete pre-open estimate or hedge")
    np.testing.assert_allclose(x.short_beta - x.long_beta, x.hedge, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(2 + x.hedge.abs(), x.gross_factor, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(x.entry_weight * x.gross_factor, UNIT, atol=1e-13, rtol=0.)
    rank = x.groupby(KEYS[:2]).expected_net.rank(method="first", ascending=False)
    if not rank.eq(x.rank_net).all():
        raise ValueError("Archived expected-net rank mismatch")
    np.testing.assert_allclose(x.size_net * x.gross_factor, (rank <= 3) * (BUDGET / 3),
                               atol=1e-13, rtol=0.)
    return x


def history(pairs, panel, paths, prices, sessions, calendar, cfg, symbols):
    """Track all opportunities at 2% gross per sector, including unselected ones."""
    book, positions = v9.execute(pairs, panel, paths, prices, sessions, calendar, cfg)
    costs = cfg["screen"]
    charges = accounting.charge_costs(positions, costs["cost_bps_per_side"], costs["borrow_rate"])
    sector = charges.symbol.map(symbols)
    if sector.isna().any():
        raise ValueError("A traded symbol has no sector")
    pnl = charges.groupby(["trade_date", sector.rename("sector")]).net_return.sum().unstack()
    earnings = pnl.reindex(index=calendar.trade_date, columns=sorted(pairs.sector.unique())).fillna(0.)
    np.testing.assert_allclose(earnings.sum(axis=1), book.net_return, rtol=0., atol=1e-13)
    return earnings


def rank(pairs, history, prices, sessions, windows):
    """All inputs end by the previous official close, even on the first evaluation day."""
    current = sessions.get_indexer(pairs.forecast_date)
    longest = max(windows.values())
    if (not sessions.is_unique or not sessions.is_monotonic_increasing
            or (current <= longest).any() or min(windows.values()) < 1):
        raise ValueError("Missing prior official sessions")
    sector = pd.Index(sorted(pairs.sector.unique()))
    etfs = pairs.groupby("sector").benchmark.first().reindex(sector)
    closes = prices.pivot(index="trade_date", columns="symbol", values="close")
    closes = closes.reindex(index=sessions, columns=etfs.to_list()).to_numpy(float)
    profits = history.reindex(index=sessions, columns=sector)
    cols = sector.get_indexer(pairs.sector)
    x = pairs.assign(asof=sessions.take(current - 1))
    for suffix, length in (("", windows["main"]), ("5", windows["additional"])):
        # A holding's only contribution to the rank is its daily marked profit up to t-1.
        trailing = profits.rolling(length, min_periods=length).sum().to_numpy()[current - 1, cols]
        prev = closes[current - 1, cols]
        start = closes[current - length - 1, cols]
        if (not np.isfinite([trailing, prev, start]).all() or (prev <= 0).any() or (start <= 0).any()):
            raise ValueError("Missing historical sector profits or ETF marks")
        x["trailing_net" + suffix] = trailing
        x["etf_return" + suffix] = prev / start - 1
        for label, values, asc in (("profit", "trailing_net", False), ("momentum", "etf_return", False),
                                   ("reversal", "etf_return", True)):
            by = x.groupby(KEYS[:2])[values + suffix]
            x["rank_" + label + suffix] = by.rank(method="first", ascending=asc).astype(int)
    return x


def allocations(x):
    """Each chosen sector receives 10%/3 including the ETF hedge."""
    gross = x.gross_factor.to_numpy()
    amount = BUDGET / 3 / gross
    result = {"model": x.size_net.to_numpy(), "all": x.entry_weight.to_numpy()}
    for name in ("profit", "momentum", "reversal", "profit5", "momentum5", "reversal5"):
        result[name] = amount * x["rank_" + name].le(3).to_numpy()
    v5.check_controls(x, np.stack([v for k, v in result.items() if k != "all"]), result["model"])
    return result


def random_weights(x, settings):
    target = x.size_net.to_numpy()
    amount = BUDGET / 3 / x.gross_factor.to_numpy()
    for label in ("random", "shuffled"):
        if label == "random":
            selected = draws.uniform_ranks(x, settings["paths"], settings["seed"]) <= 3
        else:
            selected = draws.shuffled_sets(x, target > 0, settings["paths"], settings["shuffle_seed"])
        sizes = amount * selected
        v5.check_controls(x, sizes, target)
        yield label, sizes
