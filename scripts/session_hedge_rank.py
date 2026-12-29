"""Walk-forward joint and separately calibrated day/gap ranking models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as v2_data
from scripts import continuous_spread_rank as rank
from scripts.spread_return_experiment import fold_parts


TARGETS = {"day": "day_target", "night": "night_target", "joint": "actual_return"}
ENTRY = rank.KEYS + ["end_date", "rolling_beta", "day_beta", "gap_beta", "daily_beta"]


def select_pairs(scored, hedge, cfg):
    """Use only entry betas to budget ETF trades, including four night switches."""
    if hedge == "session":
        morning, overnight = "day_beta", "gap_beta"
    elif hedge == "daily":
        morning = overnight = "daily_beta"
    elif hedge == "fixed":
        morning = overnight = "rolling_beta"
    else:
        raise ValueError("Unknown hedge")
    restricted = scored[ENTRY + ["score"]]
    pairs = rank.choose_pairs(restricted.assign(rolling_beta=restricted[morning]))
    h = pairs.hedge
    g = h if morning == overnight else rank.choose_pairs(
        restricted.assign(rolling_beta=restricted[overnight])
    ).hedge
    # Calibrated scores are already in return units. Use v2's pre-screen cap.
    sized = rank.screen(pairs, 1.0, cfg)
    days = (pairs.end_date - pairs.forecast_date).dt.days
    rate = cfg["screen"]["cost_bps_per_side"] / 10000
    fees = rate * (4 + 2*h.abs() + 8*(h-g).abs())
    borrow = cfg["screen"]["borrow_rate"] * days / 365 * (1 + (-g).clip(lower=0))
    return sized.assign(gap_hedge=g, cost_hurdle=fees + borrow,
                        accepted=sized.expected_edge.gt(fees + borrow))


def train_block(train, valid, test, keys, components, estimator, params):
    """Fit one model per target. Test outcomes never enter the scoring path."""
    medians = train[keys].median()
    if not np.isfinite(medians.to_numpy()).all():
        raise ValueError("Cannot impute a predictor with no finite training history")
    x = train[keys].fillna(medians)
    future = pd.concat([valid[keys], test[keys]], ignore_index=True).fillna(medians)
    scored = test[ENTRY].reset_index(drop=True).copy()
    diagnostics = {}
    total = np.zeros(len(test))
    for component in components:
        target = TARGETS[component]
        raw, fit = rank.fit_scores(
            x.assign(actual_return=train[target]), future, keys, estimator, params
        )
        calibration = valid[ENTRY].assign(
            score=raw[:len(valid)], actual_return=valid[target]
        )
        slope = rank.calibrate(calibration)
        scored[f"{component}_raw"] = raw[len(valid):]
        scored[f"{component}_pred"] = raw[len(valid):] * slope
        total += raw[len(valid):] * slope
        diagnostics[component] = {"calibration_slope": slope, **fit}
    return scored.assign(score=total), {"medians": medians.to_dict(), "fits": diagnostics}


def walk_forward(panel, study, cfg, hedge, *, joint=False):
    """The preceding half-year maps each component's ranking score to dollars."""
    eligible = panel[panel.forecast_date.ge(study["start"])]
    estimator = study["estimator"]
    components = ["joint"] if joint else ["day", "night"]
    forecasts, decisions, fits = [], [], []
    for index in range(study["first_test"], study["last_test"] + 1):
        train, valid, test = map(rank._ordered, fold_parts(eligible, index))
        for model in ("A", "B"):
            keys = v2_data.features(cfg, estimator, model) + cfg["predictors"]["extra"]
            test_x = test[list(dict.fromkeys(ENTRY + keys))]
            scored, diagnostic = train_block(train, valid, test_x, keys, components,
                                             estimator, cfg["ranking"])
            selected = select_pairs(scored, hedge, cfg)
            # Only after the selection is final, attach outcomes and diagnostics.
            evaluated = scored.assign(**{k: test[k] for k in TARGETS.values()})
            metrics = rank.realized_pairs(evaluated)
            for component in components:
                check = evaluated.assign(score=evaluated[f"{component}_raw"],
                                         actual_return=evaluated[TARGETS[component]])
                metrics[f"{component}_ic"] = rank.realized_pairs(check).rank_ic
            decisions.append(selected.merge(metrics, on=rank.GROUP, validate="one_to_one")
                             .assign(model=model))
            forecasts.append(evaluated.assign(model=model))
            fits.append({
                "fold": f"fold_{index:02d}", "model": model, "hedge": hedge,
                "train_rows": len(train), "train_end": str(train.end_date.max().date()),
                "validation_rows": len(valid), "validation_start": str(valid.forecast_date.min().date()),
                "validation_end": str(valid.end_date.max().date()),
                "test_start": str(test.forecast_date.min().date()), "test_rows": len(test),
                **diagnostic,
            })
    return pd.concat(forecasts, ignore_index=True), pd.concat(decisions, ignore_index=True), fits
