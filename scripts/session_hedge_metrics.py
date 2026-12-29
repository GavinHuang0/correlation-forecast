"""Whole-date net comparisons for fixed and dynamic hedges in one v3 study."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_experiment import charge_costs, performance
from scripts.continuous_spread_inference import _align
from scripts.spread_return_inference import _sample_totals


CORE = (
    "base_fixed", "base_daily", "base_session", "joint_fixed",
    "split_fixed", "split_daily", "split_session", "refit_daily", "refit_session",
)
CONTROLS = (
    "all_fixed", "all_daily", "all_session", "replay_fixed", "replay_daily", "replay_session",
)


def _contrasts(variants: tuple[str, ...]) -> list[tuple[str, str]]:
    """Specify each comparison once, even when fixed and baseline coincide."""
    pairs = [(f"{m}_{v}", "zero") for m in "AB" for v in variants]
    pairs.extend((f"B_{v}", f"A_{v}") for v in variants)
    for model in "AB":
        for variant in variants:
            if variant != "base_fixed":
                pairs.append((f"{model}_{variant}", f"{model}_base_fixed"))
            book, hedge = variant.split("_")
            if hedge != "fixed" and book != "base":
                fixed = "split_fixed" if book == "refit" else book + "_fixed"
                pairs.append((f"{model}_{variant}", f"{model}_{fixed}"))
        for candidate, base in [
            ("split_fixed", "joint_fixed"), ("refit_daily", "split_daily"),
            ("refit_session", "split_session"), ("refit_session", "refit_daily"),
        ]:
            pairs.append((f"{model}_{candidate}", f"{model}_{base}"))
    return pairs


def _net_comparisons(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Use paired draws for all arms, sampling dates within each half-year."""
    variants = CORE if set(daily.variant) == set(CORE) else CORE + CONTROLS
    arms = [f"{model}_{v}" for model in "AB" for v in variants]
    costs = cfg["screen"]
    priced = charge_costs(daily, costs["cost_bps_per_side"], costs["borrow_rate"])
    table = _align(
        priced.assign(arm=priced.model + "_" + priced.variant),
        ["fold", "trade_date"], "net_return", arms,
    )
    table["zero"] = 0.0
    annual = cfg["portfolio"]["annualization"] / len(table)
    totals = table.sum()
    folds = table.groupby(level="fold", observed=True).sum()
    settings = cfg["inference"]
    rows = []
    for block in settings["block_sessions"]:
        if block < 1 or settings["resamples"] < 1:
            raise ValueError("Block length and resamples must be positive")
        rng = np.random.default_rng([settings["seed"], block])
        draws = _sample_totals(table, block, settings["resamples"], rng)
        for candidate, base in _contrasts(variants):
            differences = (draws[candidate] - draws[base]) * annual
            low, high = np.quantile(differences, [.025, .975])
            rows.append({
                "candidate": candidate, "base": base, "block_sessions": block,
                "estimate": float((totals[candidate] - totals[base]) * annual),
                "ci_low": float(low), "ci_high": float(high),
                "folds_improved": int((folds[candidate] > folds[base]).sum()),
                "folds_total": len(folds),
            })
    return pd.DataFrame(rows)


def summarize(daily: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return v2 cost-grid metrics, component risk and primary-cost comparisons.

    Volatilities measure gross trading-session and overnight P&L separately.
    Their sum need not equal whole-day volatility. Include idle days in both.
    """
    fields = ["intraday_return", "overnight_return", "etf_turnover"]
    if not np.isfinite(daily[fields].to_numpy(float)).all():
        raise ValueError("Nonfinite component return or ETF turnover")
    contrasts = _net_comparisons(daily, cfg)
    stats = performance(daily, cfg)
    annual = cfg["portfolio"]["annualization"]
    keys = ["model", "variant", "fold"]
    components = []
    for part in (daily, daily.assign(fold="pooled")):
        values = part.groupby(keys, observed=True).agg(
            annualized_etf_turnover=("etf_turnover", "mean"),
            annualized_intraday_vol=("intraday_return", "std"),
            annualized_overnight_vol=("overnight_return", "std"),
        )
        values["annualized_etf_turnover"] *= annual
        values[["annualized_intraday_vol", "annualized_overnight_vol"]] *= np.sqrt(annual)
        components.append(values)
    return stats.join(pd.concat(components), on=keys, validate="many_to_one"), contrasts
