"""Paired inference and realized exposure checks for fixed five-session books."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_experiment import charge_costs, performance
from scripts.continuous_spread_inference import _align
from scripts.spread_return_inference import _sample_totals


VARIANTS = ("day", "night", "combined", "recent", "equal", "screened")


def _contrasts():
    for variant in VARIANTS:
        yield f"A_{variant}", "zero"
        yield f"B_{variant}", "zero"
        yield f"B_{variant}", f"A_{variant}"
    for model in "AB":
        for variant in VARIANTS:
            if variant != "combined":
                yield f"{model}_combined", f"{model}_{variant}"
        yield f"{model}_day", f"{model}_night"


def summarize(daily: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Price all arms on common dates, including cash and run-off days.

    The entry budget is fixed upstream. Gross exposure here reflects price
    changes and netting across holdings, so even matched books can differ.
    The screened v3 control may also leave capital idle. No realized exposure
    enters sizing or rescales returns.
    """
    fields = ["intraday_return", "overnight_return", "etf_turnover", "max_abs_weight"]
    if not np.isfinite(daily[fields].to_numpy(float)).all():
        raise ValueError("Nonfinite return, turnover or weight")
    costs = cfg["screen"]
    priced = charge_costs(daily, costs["cost_bps_per_side"], costs["borrow_rate"])
    priced = priced.assign(arm=priced.model + "_" + priced.variant)
    keys = ["fold", "trade_date"]
    arms = [f"{m}_{v}" for m in "AB" for v in VARIANTS]
    pnl = _align(priced, keys, "net_return", arms).assign(zero=0.)
    gross = _align(priced, keys, "gross_exposure", arms).assign(zero=0.)
    annual = cfg["portfolio"]["annualization"]
    factor = annual / len(pnl)
    totals = pnl.sum()
    folds = pnl.groupby(level="fold", observed=True).sum()
    settings = cfg["inference"]
    rows = []
    for block in settings["block_sessions"]:
        if block < 1 or settings["resamples"] < 1:
            raise ValueError("Block length and resamples must be positive")
        rng = np.random.default_rng([settings["seed"], block])
        draws = _sample_totals(pnl, block, settings["resamples"], rng)
        for candidate, base in _contrasts():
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

    by = ["model", "variant", "fold"]
    ref = priced[priced.variant.eq("combined")].set_index(["model", *keys]).gross_exposure
    aligned = priced.join(ref.rename("reference"), on=["model", *keys], validate="many_to_one")
    aligned["abs_gap"] = (aligned.gross_exposure - aligned.reference).abs()
    extra = pd.concat([aligned, aligned.assign(fold="pooled")]).groupby(by, observed=True).agg(
        annualized_etf_turnover=("etf_turnover", "mean"),
        mean_abs_gross_gap_vs_combined=("abs_gap", "mean"),
    )
    extra["annualized_etf_turnover"] *= annual
    portfolio = performance(daily, cfg).join(extra, on=by, validate="many_to_one")
    return portfolio, pd.DataFrame(rows)
