"""Opportunity scores for the fixed-budget top-three portfolios."""

from __future__ import annotations

import numpy as np
import pandas as pd


DATE = ["model", "fold", "forecast_date"]
FACTORS = {"vol": "sector_vol", "hedge": "hedge_burden", "downside": "downside"}


def adjusted(edge, relative):
    """Monotone penalty even when the number of slots forces a negative estimate."""
    if not np.isfinite(edge).all() or not np.isfinite(relative).all() or (relative <= 0).any():
        raise ValueError("Invalid risk or forecast")
    return np.where(edge >= 0, edge / relative, edge * relative)


def rank(frame):
    """Scale risk against eligible sectors for each decision, never across dates."""
    keys = [*DATE, "sector"]
    if frame.duplicated(keys).any() or frame[keys].isna().any().any():
        raise ValueError("Expected one opportunity per sector")
    scores = frame.sort_values(keys, ignore_index=True)
    by = [scores[key] for key in DATE]
    if not scores.groupby(DATE).sector.transform("size").eq(scores.available).all():
        raise ValueError("Inconsistent sector counts")
    ratios = {}
    for name, field in FACTORS.items():
        raw = scores[field]
        positive = raw.where(raw.gt(0) & np.isfinite(raw))
        median = positive.groupby(by).transform("median")
        ratios[name] = (positive / median).fillna(1.)
    ratios["combined"] = np.cbrt(ratios["vol"] * ratios["hedge"] * ratios["downside"])
    scores["score_net"] = scores.expected_net
    for name, relative in ratios.items():
        scores["score_" + name] = adjusted(scores.expected_net, relative)
    for name in ["net", *ratios]:
        scores["rank_" + name] = scores["score_" + name].groupby(by).rank(
            method="first", ascending=False
        ).astype(int)
    if not scores.rank_net.eq(scores["rank"]).all():
        raise ValueError("Ranking differs from v5")
    return scores


def allocate(pairs, unit, variants):
    """Allocate equal initial gross per selected sector, including the ETF leg."""
    slots = pairs.available.clip(upper=3)
    per_stock = unit * pairs.available / slots / pairs.gross_factor
    result = {"all": pairs.entry_weight.to_numpy()}
    for name in variants:
        chosen = pairs["rank_" + name].le(slots)
        result[name] = per_stock.where(chosen, 0.).to_numpy()
    validate(pairs, unit, result)
    return result


def validate(pairs, unit, allocations):
    by = [pairs[key] for key in DATE]
    for name, weights in allocations.items():
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Invalid stock size")
        budget = pairs.gross_factor * weights
        selected = budget.gt(0).groupby(by).transform("sum")
        target = pairs.available if name == "all" else pairs.available.clip(upper=3)
        if not selected.eq(target).all():
            raise ValueError("Incorrect number of sectors")
        np.testing.assert_allclose(budget.groupby(by).transform("sum"), pairs.available * unit,
                                   rtol=0., atol=1e-14)
