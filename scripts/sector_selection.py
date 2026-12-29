"""Pre-open sector rankings and matched allocations for the v5 experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import sector_selection_draws as draws


DATE = ["fold", "forecast_date"]
KEYS = DATE + ["sector"]
STOCK = DATE + ["model", "stock"]


def opportunities(pairs, predictions, calibration, cfg):
    """Apply dollar forecasts to the exact v4 recent pair, including zero-edge folds."""
    columns = [*KEYS, "model", "benchmark", "end_date", "long", "short", "hedge", "entry_weight"]
    picks = pairs.loc[pairs.variant.eq("recent") & pairs.accepted, columns].copy()
    if picks.empty or picks.duplicated(KEYS + ["model"]).any():
        raise ValueError("Expected one recent pair per sector, date and model")
    if not picks.groupby(KEYS).model.nunique().eq(2).all() or set(picks.model) != {"A", "B"}:
        raise ValueError("Model universes do not match")
    scores = predictions.set_index(STOCK)
    if not scores.index.is_unique:
        raise ValueError("Duplicate stock forecast")
    for leg in ["long", "short"]:
        keys = pd.MultiIndex.from_frame(picks[DATE + ["model", leg]])
        fields = scores[["score", "rolling_beta", "sector", "benchmark"]].reindex(keys)
        if fields.isna().any().any() or any(
            not np.array_equal(fields[col], picks[col]) for col in ("sector", "benchmark")
        ):
            raise ValueError("Missing or mismatched stock forecast")
        picks[leg + "_score"] = fields.score.to_numpy()
        picks[leg + "_beta"] = fields.rolling_beta.to_numpy()
    np.testing.assert_allclose(picks.hedge, picks.short_beta - picks.long_beta, atol=1e-12, rtol=0.)
    picks = picks.merge(calibration[["fold", "model", "recent_fallback"]],
                        on=["fold", "model"], how="left", validate="many_to_one")
    forecast = picks.long_score - picks.short_score
    if (picks.recent_fallback.isna().any() or not np.isfinite(forecast).all()
            or forecast.lt(0).any() or not forecast.eq(0).equals(picks.recent_fallback)):
        raise ValueError("Inconsistent recent calibration or stock ordering")
    h = picks.hedge
    gross = 2 + h.abs()
    days = (picks.end_date - picks.forecast_date).dt.days
    if not days.gt(0).all():
        raise ValueError("Invalid holding dates")
    costs = cfg["screen"]
    estimated = 2 * costs["cost_bps_per_side"] / 10000 * gross
    estimated += costs["borrow_rate"] * days / 365 * (1 + (-h).clip(lower=0.))
    picks["gross_factor"] = gross
    picks["expected_gross"] = forecast / gross
    picks["expected_cost"] = estimated / gross
    picks["expected_net"] = (forecast - estimated) / gross
    by = ["model", *DATE]
    # Alphabetical ordering supplies the deterministic tie break.
    picks = picks.sort_values([*by, "sector"], ignore_index=True)
    groups = picks.groupby(by)
    picks["rank"] = groups.expected_net.rank(method="first", ascending=False).astype(int)
    picks["available"] = groups.sector.transform("size")
    return picks


def weights(pairs, unit, sizes):
    """Return dollars on each stock leg. Empty slots earn zero in the cash arm."""
    base = unit / pairs.gross_factor.to_numpy()
    np.testing.assert_allclose(base, pairs.entry_weight, rtol=0., atol=1e-14)
    available = pairs.available.to_numpy()
    ranks = pairs["rank"].to_numpy()
    result = {"all": pairs.entry_weight.to_numpy()}
    for k in sizes:
        if k <= 0:
            raise ValueError("Invalid number of sectors")
        result[f"top{k}"] = base * available / np.minimum(k, available) * (ranks <= k)
    result["cash"] = result["top2"] * pairs.expected_net.gt(0).to_numpy()
    for name, allocated in result.items():
        if name == "cash":
            continue
        gross = pd.Series(allocated * pairs.gross_factor.to_numpy(), index=pairs.index)
        total = gross.groupby([pairs.fold, pairs.forecast_date]).transform("sum")
        np.testing.assert_allclose(total, unit * available, rtol=0., atol=1e-14)
    return result


def controls(pairs, actual, settings):
    """Yield randomized allocations matching each candidate's slot sizes and counts."""
    keys = pairs[KEYS]
    count, seed = settings["paths"], settings["seed"]
    random_order = draws.uniform_ranks(keys, count, seed)
    for name, selected in actual.items():
        if name == "all":
            continue
        k = 2 if name == "cash" else int(name[3:])
        taken = pd.Series(selected > 0, index=pairs.index)
        slots = taken.groupby([pairs.fold, pairs.forecast_date]).transform("sum").to_numpy()
        sector_gross = (pairs.entry_weight * pairs.gross_factor).to_numpy()
        available = pairs.available.to_numpy()
        budget = sector_gross * available / np.minimum(available, k)
        amount = budget / pairs.gross_factor.to_numpy()
        arm = "random_cash" if name == "cash" else f"random{k}"
        yield arm, name, (random_order <= slots) * amount
        if name == "top2":
            shuffled = draws.shuffled_sets(keys, selected > 0, count, seed + 1)
            yield "shuffled2", name, shuffled * amount
