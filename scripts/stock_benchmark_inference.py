"""Paired benchmark inference for stock pickers on one common sector schedule."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.continuous_spread_inference import _align
from scripts.sector_risk_inference import _sharpe
from scripts.spread_return_inference import _sample_totals


PICKERS = ["A", "B", "reversal", "momentum", "random"]


def _contrasts():
    for name in PICKERS:
        yield name, "zero"
    yield "B", "A"
    for model in ("A", "B"):
        for benchmark in ("reversal", "momentum", "random"):
            yield model, benchmark
    for benchmark in ("reversal", "momentum"):
        yield benchmark, "random"


def comparisons(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compare priced portfolios, resampling identical dates within each fold.

    A positive difference favors the candidate. Sharpe comparisons subtract
    the two net Sharpe ratios. The random benchmark is an average of priced
    paths, so its volatility cannot represent any one portfolio. Omit its
    Sharpe and condition return intervals on the daily random-path means.
    """
    frame = daily.assign(arm=daily.variant)
    keys = ["fold", "trade_date"]
    pnl = _align(frame, keys, "net_return", PICKERS).assign(zero=0.)
    gross = _align(frame, keys, "gross_exposure", PICKERS).assign(zero=0.)
    n = len(pnl)
    annual = cfg["portfolio"]["annualization"]
    folds = pnl.groupby(level="fold", observed=True).sum()
    totals = pnl.sum()
    squares = pnl.drop(columns=["random", "zero"]) ** 2
    ratios = _sharpe(totals[squares.columns], squares.sum(), n, annual)
    ratios["zero"] = 0.
    ratios["random"] = np.nan
    moments = pd.concat({"pnl": pnl, "squares": squares}, axis=1)
    settings = cfg["inference"]
    rows = []
    for block in settings["block_sessions"]:
        if block < 1 or settings["resamples"] < 1:
            raise ValueError("Block length and resamples must be positive")
        rng = np.random.default_rng([settings["seed"], block])
        draws = _sample_totals(moments, block, settings["resamples"], rng)
        samples = draws["pnl"]
        sharpes = _sharpe(samples[squares.columns], draws["squares"], n, annual).assign(zero=0.)
        for candidate, base in _contrasts():
            gap = gross[candidate] - gross[base]
            net = (samples[candidate] - samples[base]) * (annual / n)
            low, high = np.quantile(net, [.025, .975])
            ratio = ratios[candidate] - ratios[base]
            valid, lo, hi = 0, np.nan, np.nan
            if np.isfinite(ratio):
                diff = (sharpes[candidate] - sharpes[base]).dropna()
                valid = len(diff)
                if valid:
                    lo, hi = np.quantile(diff, [.025, .975])
            rows.append({
                "candidate": candidate, "base": base, "block_sessions": block,
                "estimate": (totals[candidate] - totals[base]) * (annual / n),
                "ci_low": low, "ci_high": high,
                "folds_improved": int((folds[candidate] - folds[base] > 1e-12).sum()),
                "folds_total": len(folds),
                "mean_gross_gap": gap.mean(), "mean_abs_gross_gap": gap.abs().mean(),
                "sharpe_estimate": ratio, "sharpe_ci_low": lo, "sharpe_ci_high": hi,
                "sharpe_resamples": valid,
            })
    return pd.DataFrame(rows)
