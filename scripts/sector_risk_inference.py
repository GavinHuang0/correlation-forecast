"""Paired net-return and Sharpe intervals for the top-three risk rankings."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_inference import _align
from scripts.spread_return_inference import _sample_totals


def _contrasts(variants, base):
    benchmarks = list(dict.fromkeys(v for v in (base, "all", "random3") if v in variants))
    for name in variants:
        yield f"A_{name}", "zero"
        yield f"B_{name}", "zero"
        yield f"B_{name}", f"A_{name}"
        if name == "shuffled3":
            if "combined" in variants:
                for model in "AB":
                    yield f"{model}_combined", f"{model}_shuffled3"
            continue
        # Among benchmarks keep only base vs all, base vs random, and all vs random.
        start = benchmarks.index(name) + 1 if name in benchmarks else 0
        for ref in benchmarks[start:]:
            for model in "AB":
                yield f"{model}_{name}", f"{model}_{ref}"


def _sharpe(total, squares, n, annual):
    """Annualized mean / sample SD, guarding against cancellation for flat draws."""
    ss = squares - total**2 / n
    valid = ss > 4 * n * np.finfo(float).eps * squares
    return (total / n) * np.sqrt(annual * (n - 1)) / np.sqrt(ss.where(valid))


def comparisons(daily: pd.DataFrame, cfg: dict, variants, base="net") -> pd.DataFrame:
    """Resample complete dates within folds, using identical draws for both moments.

    Net estimates are annualized arithmetic differences. Sharpe estimates use
    zero cash return, and compare ratios computed separately for the two books.
    Against cash, report absolute Sharpe. A random-path mean cannot be treated
    as one portfolio for volatility, so its Sharpe comparisons are omitted.
    """
    variants = list(variants)
    if base not in variants or len(set(variants)) != len(variants):
        raise ValueError("Expected distinct variants including the base")
    arms = [f"{model}_{v}" for model in "AB" for v in variants]
    frame = daily.assign(arm=daily.model + "_" + daily.variant)
    keys = ["fold", "trade_date"]
    pnl = _align(frame, keys, "net_return", arms).assign(zero=0.)
    gross = _align(frame, keys, "gross_exposure", arms).assign(zero=0.)
    annual = cfg["portfolio"]["annualization"]
    n = len(pnl)
    totals = pnl.sum()
    folds = pnl.groupby(level="fold", observed=True).sum()
    moments = pd.concat({"pnl": pnl, "squares": pnl**2}, axis=1)
    ratio = _sharpe(totals, moments["squares"].sum(), n, annual)
    ratio["zero"] = 0.
    for arm in arms:
        if arm in ("A_random3", "B_random3", "A_shuffled3", "B_shuffled3"):
            ratio[arm] = np.nan

    settings = cfg["inference"]
    rows = []
    for block in settings["block_sessions"]:
        if block < 1 or settings["resamples"] < 1:
            raise ValueError("Block length and resamples must be positive")
        rng = np.random.default_rng([settings["seed"], block])
        draws = _sample_totals(moments, block, settings["resamples"], rng)
        samples = draws["pnl"]
        ratios = _sharpe(samples, draws["squares"], n, annual).assign(zero=0.)
        for candidate, ref in _contrasts(variants, base):
            net = (samples[candidate] - samples[ref]) * (annual / n)
            low, high = np.quantile(net, [.025, .975])
            estimate = ratio[candidate] - ratio[ref]
            valid, lo, hi = 0, np.nan, np.nan
            if np.isfinite(estimate):
                differences = (ratios[candidate] - ratios[ref]).dropna()
                valid = len(differences)
                if valid:
                    lo, hi = np.quantile(differences, [.025, .975])
            gap = gross[candidate] - gross[ref]
            rows.append({
                "candidate": candidate, "base": ref, "block_sessions": block,
                "estimate": (totals[candidate] - totals[ref]) * (annual / n),
                "ci_low": low, "ci_high": high,
                "folds_improved": int((folds[candidate] > folds[ref]).sum()),
                "folds_total": len(folds),
                "mean_gross_gap": gap.mean(), "mean_abs_gross_gap": gap.abs().mean(),
                "sharpe_estimate": estimate, "sharpe_ci_low": lo, "sharpe_ci_high": hi,
                "sharpe_resamples": valid,
            })
    return pd.DataFrame(rows)
