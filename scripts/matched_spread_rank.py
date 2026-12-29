"""V4 walk-forward component calibration and equal gross allocations by sector."""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import continuous_spread_rank as rank
from scripts.session_hedge_rank import ENTRY
from scripts.spread_return_experiment import fold_parts


COMPONENTS = ("day", "night")
KEYS = rank.KEYS + ["model"]


def validation_stats(valid, scores, target):
    """Use the actual top and bottom of each validation sector's ranking."""
    labels = valid[ENTRY].assign(score=scores, actual_return=valid[target])
    gaps = rank.choose_pairs(labels).gap.to_numpy()
    edges = rank.realized_pairs(labels).realized_edge.to_numpy()
    scale = np.sqrt(np.mean(gaps**2))
    return scale, np.mean(gaps * edges) / scale if scale else 0.


def day_weight(history, shrink):
    """Pool signed edges first so a poor window offsets a good one."""
    if not len(history) or not 0 <= shrink <= 1:
        raise ValueError("Invalid calibration history or shrinkage")
    means = np.mean(history, axis=0).clip(min=0)
    if means.shape != (2,) or not np.isfinite(means).all():
        raise ValueError("Expected finite day and night coefficients")
    weight = means[0] / means.sum() if means.sum() > 0 else .5
    return (1 - shrink) * weight + shrink * .5


def fit_vintage(train, valid, test_x, features, estimator, params):
    """Rebuild one vintage with the same train-only imputation and fit as v3."""
    medians = train[features].median()
    x = train[features].fillna(medians)
    future = pd.concat([valid[features], test_x[features]], ignore_index=True).fillna(medians)
    result = test_x[ENTRY].reset_index(drop=True).copy()
    stats = {}
    for part in COMPONENTS:
        target = part + "_target"
        raw, _ = rank.fit_scores(
            x.assign(actual_return=train[target]), future, features, estimator, params
        )
        scale, edge = validation_stats(valid, raw[:len(valid)], target)
        stats[part + "_scale"] = scale
        stats[part + "_edge"] = edge
        result[part + "_raw"] = raw[len(valid):]
        result[part + "_std"] = raw[len(valid):] / scale if scale else 0.
    return result, stats


def walk_forward(panel, study, cfg, settings):
    """Use one disjoint validation vintage per test, model and study."""
    sample = panel[panel.forecast_date.ge(study["start"])]
    estimator = study["estimator"]
    scores, diagnostics = [], []
    histories = {m: deque(maxlen=settings["windows"]) for m in "AB"}
    for index in range(study["first_test"], study["last_test"] + 1):
        train, valid, test = map(rank._ordered, fold_parts(sample, index))
        for model, history in histories.items():
            features = data.features(cfg, estimator, model) + cfg["predictors"]["extra"]
            test_x = test[list(dict.fromkeys(ENTRY + features))]
            scored, stats = fit_vintage(train, valid, test_x, features, estimator, cfg["ranking"])
            edges = [stats[part + "_edge"] for part in COMPONENTS]
            history.append(edges)
            pooled = day_weight(history, settings["shrink_to_equal"])
            recent = day_weight([edges], 0.)
            scores.append(scored.assign(model=model, combined_weight=pooled, recent_weight=recent))
            diagnostics.append({
                "fold": test.fold.iloc[0], "model": model,
                "train_end": train.end_date.max(), "valid_start": valid.forecast_date.min(),
                "valid_end": valid.end_date.max(), "test_start": test.forecast_date.min(),
                "windows": len(history), **stats, "recent_weight": recent,
                "recent_fallback": max(edges) <= 0, "combined_weight": pooled,
            })
    return pd.concat(scores, ignore_index=True), pd.DataFrame(diagnostics)


def verify_forecasts(scores, archive):
    """Check each forecast key and raw score against the frozen split ranks."""
    columns = ["day_raw", "night_raw"]
    ours = scores.set_index(KEYS).sort_index()[columns]
    prior = archive.set_index(KEYS).sort_index()[columns]
    pd.testing.assert_index_equal(ours.index, prior.index)
    np.testing.assert_allclose(ours, prior, atol=1e-12, rtol=0.)
    return float((ours - prior).abs().max().max())


def select(scores, settings):
    """Rank on pre-open scores alone. All matched arms share any tie omissions."""
    matched = settings["matched"]
    budget = settings["gross_per_sector"]
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("Expected a positive gross budget")
    entries, forecasts = [], []
    for model in "AB":
        block = scores[scores.model.eq(model)]
        for variant in matched:
            if variant in COMPONENTS:
                signal = block[variant + "_raw"]
            else:
                w = .5 if variant == "equal" else block[variant + "_weight"]
                signal = w * block.day_std + (1 - w) * block.night_std
            scored = block[ENTRY].assign(score=signal)
            pairs = rank.choose_pairs(scored).assign(model=model, variant=variant)
            entries.append(pairs)
            forecasts.append(scored[rank.KEYS + ["score"]].assign(model=model, variant=variant))
    pairs = pd.concat(entries, ignore_index=True)
    groups = pairs.groupby(rank.GROUP)
    if not groups.size().eq(2 * len(matched)).all():
        raise ValueError("Unmatched sector dates")
    common = groups.gap.transform("min").gt(0)
    weight = budget / (2 + pairs.hedge.abs())
    pairs = pairs.assign(accepted=common, entry_weight=weight.where(common, 0.))
    gross = pairs.entry_weight * (2 + pairs.hedge.abs())
    np.testing.assert_allclose(gross, budget * common, atol=1e-14, rtol=0)
    return pairs, pd.concat(forecasts, ignore_index=True)


def evaluate(forecasts, panel):
    """Measure full-horizon ordering and component ICs only after the decision."""
    targets = ["actual_return", "day_target", "night_target"]
    joined = forecasts.merge(panel[rank.KEYS + targets], on=rank.KEYS,
                             how="left", validate="many_to_one")
    if not np.isfinite(joined[targets].to_numpy()).all():
        raise ValueError("Missing evaluation labels")
    rows = []
    for (model, variant), block in joined.groupby(["model", "variant"]):
        stats = rank.realized_pairs(block)
        for part in COMPONENTS:
            labels = block.assign(actual_return=block[part + "_target"])
            stats[part + "_ic"] = rank.realized_pairs(labels).rank_ic
        rows.append(stats.assign(model=model, variant=variant))
    return pd.concat(rows, ignore_index=True)
