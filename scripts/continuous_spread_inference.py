"""Paired whole-date block inference for continuous stock/ETF portfolios."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.spread_return_inference import _sample_totals


def _align(
    frame: pd.DataFrame, keys: list[str], value: str, arms: list[str]
) -> pd.DataFrame:
    """Require one observation per arm at each date or sector-date."""
    if frame.empty or frame[keys + ["arm"]].isna().any().any():
        raise ValueError(f"Empty or missing keys for {value}")
    if not np.isfinite(frame[value].to_numpy(float)).all():
        raise ValueError(f"Nonfinite {value}")
    if frame.duplicated(keys + ["arm"]).any():
        raise ValueError(f"Duplicate {value} within an arm")
    if frame.groupby(keys[1], observed=True)["fold"].nunique().gt(1).any():
        raise ValueError("Dates cannot belong to multiple folds")
    wide = frame.pivot(index=keys, columns="arm", values=value)
    if set(wide.columns) != set(arms) or wide.isna().any().any():
        raise ValueError(f"Unmatched {value} between arms")
    return wide[arms].sort_index()


def _tables(daily: pd.DataFrame, ranks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = ["screened", "all"]
    if set(daily["variant"]) != set(variants):
        variants += ["replay", "intraday"]
    if set(daily["variant"]) != set(variants) or set(daily["model"]) != {"A", "B"}:
        raise ValueError("Expected A and B with screened, all and optional replay/intraday")
    arms = [f"{model}_{variant}" for variant in variants for model in "AB"]
    pnl = _align(
        daily.assign(arm=daily["model"].astype(str) + "_" + daily["variant"].astype(str)),
        ["fold", "trade_date"], "net_return", arms,
    )
    ic = _align(
        ranks.assign(arm=ranks["model"]),
        ["fold", "forecast_date", "sector"], "rank_ic", ["A", "B"],
    )
    # Keep dates together in each draw and divide by the resampled sector
    # count. Earlier folds contain fewer sectors on some dates.
    ic["count"] = 1.0
    ic = ic.groupby(level=["fold", "forecast_date"], observed=True).sum()
    pnl["count"] = 1.0
    if not ic.index.isin(pnl.index).all() or set(ranks["fold"]) != set(daily["fold"]):
        raise ValueError("Ranks and portfolios must share the entry calendar")
    return pnl, ic


def _pnl_pairs(arms: list[str]) -> list[tuple[str, str]]:
    pairs = [(arm, "zero") for arm in arms]
    pairs += [(arm, "A" + arm[1:]) for arm in arms if arm.startswith("B_")]
    comparisons = [("screened", "all")]
    if "A_replay" in arms:
        comparisons += [("all", "replay"), ("replay", "intraday")]
    pairs += [
        (f"{model}_{candidate}", f"{model}_{base}")
        for model in "AB" for candidate, base in comparisons
    ]
    return pairs


def compare(daily: pd.DataFrame, ranks: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compare one study at the primary execution cost, including days in cash.

    Net effects are annualized arithmetic differences in decimal units.
    Rank effects are differences in mean sector-date Spearman correlation.
    Ranks use entry dates, while portfolios also include the final holding days.
    """
    pnl, ic = _tables(daily, ranks)
    pnl_pairs = _pnl_pairs([arm for arm in pnl.columns if arm != "count"])
    ic_pairs = [("A", "zero"), ("B", "zero"), ("B", "A")]
    settings = cfg["inference"]
    annual = cfg["portfolio"]["annualization"]
    rows = []
    for block in settings["block_sessions"]:
        if block < 1 or settings["resamples"] < 1:
            raise ValueError("Block length and resamples must be positive")
        rng = np.random.default_rng([settings["seed"], block])
        for metric, table, pairs, factor in (
            ("annualized_net", pnl, pnl_pairs, annual),
            ("rank_ic", ic, ic_pairs, 1),
        ):
            table = table.assign(zero=0.0)
            totals = table.sum()
            by_fold = table.groupby(level="fold", observed=True).sum()
            draws = _sample_totals(table, block, settings["resamples"], rng)
            for candidate, base in pairs:
                estimate = factor * (totals[candidate] - totals[base]) / totals["count"]
                samples = factor * (draws[candidate] - draws[base]) / draws["count"]
                low, high = np.quantile(samples, [0.025, 0.975])
                rows.append({
                    "metric": metric,
                    "candidate": candidate,
                    "base": base,
                    "block_sessions": block,
                    "estimate": float(estimate),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "folds_improved": int((by_fold[candidate] > by_fold[base]).sum()),
                    "folds_total": len(by_fold),
                })
    return pd.DataFrame(rows)
