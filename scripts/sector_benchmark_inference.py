"""Aligned whole-date inference for experiment 11's sector selection rules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_inference import _align
from scripts.spread_return_inference import _sample_totals


VARIANTS = ("model", "profit", "momentum", "reversal", "profit5", "momentum5",
            "reversal5", "random", "shuffled", "all")
COMMON_SCHEDULES = {"momentum", "reversal", "momentum5", "reversal5", "random", "all"}


def _contrasts():
    for model in "AB":
        candidate = f"{model}_model"
        yield candidate, "zero", False
        for variant in VARIANTS:
            if variant != "model":
                yield candidate, f"{model}_{variant}", False
    for variant in VARIANTS:
        yield f"B_{variant}", f"A_{variant}", variant in COMMON_SCHEDULES


def comparisons(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compare each sector ranker with its controls and B with A under each rule.

    Include every trading date, even when no entry is scheduled. All arms use
    identical non-circular blocks within each fold. For random and shuffled
    controls, condition on daily means of separately costed portfolios. The
    same_schedule flag identifies cross-model comparisons on common sector
    sets by design, including paired draws for independent random selection.
    """
    arms = [f"{model}_{variant}" for model in "AB" for variant in VARIANTS]
    frame = daily.assign(arm=daily.model.astype(str) + "_" + daily.variant.astype(str))
    keys = ["fold", "trade_date"]
    pnl = _align(frame, keys, "net_return", arms).assign(zero=0.)
    gross = _align(frame, keys, "gross_exposure", arms).assign(zero=0.)
    annual_scale = cfg["portfolio"]["annualization"] / len(pnl)
    totals = pnl.sum()
    folds = pnl.groupby(level="fold", observed=True).sum()
    settings = cfg["inference"]
    rows = []
    for block in settings["block_sessions"]:
        if block < 1 or settings["resamples"] < 1:
            raise ValueError("Block length and resamples must be positive")
        rng = np.random.default_rng([settings["seed"], block])
        draws = _sample_totals(pnl, block, settings["resamples"], rng)
        for candidate, base, same_schedule in _contrasts():
            estimate = totals[candidate] - totals[base]
            low, high = np.quantile(draws[candidate] - draws[base], [.025, .975])
            gap = gross[candidate] - gross[base]
            rows.append({
                "candidate": candidate, "base": base, "block_sessions": block,
                "same_schedule": same_schedule,
                "estimate": estimate * annual_scale,
                "ci_low": low * annual_scale, "ci_high": high * annual_scale,
                "period_estimate": estimate, "period_ci_low": low, "period_ci_high": high,
                "folds_improved": int((folds[candidate] - folds[base] > 1e-12).sum()),
                "folds_total": len(folds),
                "mean_gross_gap": gap.mean(), "mean_abs_gross_gap": gap.abs().mean(),
            })
    return pd.DataFrame(rows)
