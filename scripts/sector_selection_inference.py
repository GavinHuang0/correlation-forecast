"""Paired whole-date inference for sector selection and concentration controls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_inference import _align
from scripts.spread_return_inference import _sample_totals


def _contrasts(variants):
    for name in variants:
        yield f"A_{name}", "zero"
        yield f"B_{name}", "zero"
        yield f"B_{name}", f"A_{name}"
    for model in "AB":
        for name in variants:
            if name.startswith("top"):
                selected = f"{model}_{name}"
                random = f"{model}_random{name[3:]}"
                yield selected, f"{model}_all"
                yield selected, random
                yield random, f"{model}_all"
        for k in (2, 3):
            if f"shuffled{k}" in variants:
                yield f"{model}_top{k}", f"{model}_shuffled{k}"
                yield f"{model}_shuffled{k}", f"{model}_all"
        for base in ("all", "top2", "random_cash"):
            yield f"{model}_cash", f"{model}_{base}"


def comparisons(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compare annualized net returns after execution, including days in cash.

    Each random benchmark supplies one daily average across paths priced
    individually. Blocks measure historical uncertainty conditional on these
    averages. Variation among random paths is a separate diagnostic.
    """
    variants = ["all", "top2", "random2", "cash", "random_cash"]
    for k in (2, 3):
        if daily.variant.eq(f"shuffled{k}").any():
            variants.append(f"shuffled{k}")
    for k in (1, 3):
        optional = [f"top{k}", f"random{k}"]
        if daily.variant.isin(optional).any():
            variants.extend(optional)
    arms = [f"{model}_{variant}" for model in "AB" for variant in variants]
    frame = daily.assign(arm=daily.model + "_" + daily.variant)
    keys = ["fold", "trade_date"]
    pnl = _align(frame, keys, "net_return", arms).assign(zero=0.)
    gross = _align(frame, keys, "gross_exposure", arms).assign(zero=0.)
    factor = cfg["portfolio"]["annualization"] / len(pnl)
    totals = pnl.sum()
    folds = pnl.groupby(level="fold", observed=True).sum()
    settings = cfg["inference"]
    rows = []
    for block in settings["block_sessions"]:
        if block < 1 or settings["resamples"] < 1:
            raise ValueError("Block length and resamples must be positive")
        rng = np.random.default_rng([settings["seed"], block])
        draws = _sample_totals(pnl, block, settings["resamples"], rng)
        for candidate, base in _contrasts(variants):
            samples = (draws[candidate] - draws[base]) * factor
            low, high = np.quantile(samples, [.025, .975])
            gap = gross[candidate] - gross[base]
            rows.append({
                "candidate": candidate, "base": base, "block_sessions": block,
                "estimate": float((totals[candidate] - totals[base]) * factor),
                "ci_low": float(low), "ci_high": float(high),
                "folds_improved": int((folds[candidate] > folds[base]).sum()),
                "folds_total": len(folds),
                "mean_gross_gap": gap.mean(), "mean_abs_gross_gap": gap.abs().mean(),
            })
    return pd.DataFrame(rows)
