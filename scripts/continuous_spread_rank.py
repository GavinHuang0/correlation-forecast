"""Within-sector pairwise ranking and pre-open trade selection for spread v2."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBRanker

from scripts import continuous_spread_data as data
from scripts.spread_return_experiment import fold_parts


GROUP = ["fold", "forecast_date", "sector"]
KEYS = GROUP + ["stock", "benchmark"]
NAMES = 6
I, J = np.triu_indices(NAMES, 1)


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or not frame.groupby(GROUP).size().eq(NAMES).all():
        raise ValueError("Expected six stocks in every sector-date")
    if frame.duplicated(GROUP + ["stock"]).any():
        raise ValueError("Duplicate stock in a sector-date")
    return frame.sort_values(GROUP + ["stock"], ignore_index=True)


def _center(values: np.ndarray) -> np.ndarray:
    groups = values.reshape(-1, NAMES, values.shape[1])
    return (groups - groups.mean(axis=1, keepdims=True)).reshape(values.shape)


def fit_scores(train, future, keys, estimator, params):
    """Future contains explanatory variables only. Both frames are group-sorted."""
    x, z = train[keys].to_numpy(float), future[keys].to_numpy(float)
    y = train.actual_return.to_numpy().reshape(-1, NAMES)
    if not all(np.isfinite(a).all() for a in (x, z, y)):
        raise ValueError("Nonfinite training label or feature")
    if estimator == "pairwise_tree":
        # XGBoost groups contiguous rows by query. Alphabetical order breaks ties.
        relevance = y.argsort(axis=1, kind="stable").argsort(axis=1).ravel()
        ranker = XGBRanker(**params["tree"])
        ranker.fit(x, relevance, group=np.full(len(y), NAMES, dtype=np.int32))
        return ranker.predict(z).astype(float), {"features": keys}
    if estimator != "pairwise_logit":
        raise ValueError("Unknown ranking loss")

    centered = _center(x)
    scale = centered.std(axis=0)
    keep = scale >= 1e-10
    if not keep.any():
        raise ValueError("No within-sector information in training")
    x = (centered[:, keep] / scale[keep]).reshape(len(y), NAMES, -1)
    margin = y[:, I] - y[:, J]
    # A tie gives no ordering information. Both orientations receive equal weight.
    diff = (x[:, I] - x[:, J])[margin != 0]
    outcome = margin[margin != 0] > 0
    if not len(diff):
        raise ValueError("All pair outcomes are tied")
    penalty = params["lambda"]
    ranker = LogisticRegression(
        C=1 / (penalty * 2 * len(diff)), fit_intercept=False, solver="lbfgs",
        tol=1e-9, max_iter=1000,
    )
    ranker.fit(np.vstack([diff, -diff]), np.r_[outcome, ~outcome])
    score = ranker.decision_function(_center(z)[:, keep] / scale[keep])
    return score, {
        "features": np.asarray(keys)[keep].tolist(), "scale": scale[keep].tolist(),
        "coefficients": ranker.coef_[0].tolist(), "distinct_pairs": len(diff),
    }


def choose_pairs(scored: pd.DataFrame) -> pd.DataFrame:
    """Return the opposite ends of each sector's ranking without future returns."""
    ordered = _ordered(scored)
    values = ordered.score.to_numpy().reshape(-1, NAMES)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite ranking score")
    offset = np.arange(len(values)) * NAMES
    top = ordered.iloc[offset + values.argmax(1)].reset_index(drop=True)
    bottom = ordered.iloc[offset + values.argmin(1)].reset_index(drop=True)
    return top[GROUP + ["benchmark", "end_date"]].assign(
        long=top.stock, short=bottom.stock, gap=top.score - bottom.score,
        hedge=bottom.rolling_beta - top.rolling_beta,
    )


def realized_pairs(scored: pd.DataFrame) -> pd.DataFrame:
    """Post-decision evaluation. Entry and cost rules never use these outcomes."""
    ordered = _ordered(scored)
    score = ordered.score.to_numpy().reshape(-1, NAMES)
    actual = ordered.actual_return.to_numpy().reshape(-1, NAMES)
    idx = np.arange(len(score))
    realized = actual[idx, score.argmax(1)] - actual[idx, score.argmin(1)]
    concordance = np.sign(score[:, I] - score[:, J]) * np.sign(actual[:, I] - actual[:, J])
    sr = pd.DataFrame(score).rank(axis=1).to_numpy() - (NAMES + 1) / 2
    ar = pd.DataFrame(actual).rank(axis=1).to_numpy() - (NAMES + 1) / 2
    denom = np.linalg.norm(sr, axis=1) * np.linalg.norm(ar, axis=1)
    ic = np.divide((sr * ar).sum(axis=1), denom, out=np.zeros(len(sr)), where=denom>0)
    return ordered.iloc[::NAMES][GROUP].reset_index(drop=True).assign(
        realized_edge=realized, rank_ic=ic, pair_accuracy=0.5 + 0.5 * concordance.mean(1)
    )


def calibrate(valid: pd.DataFrame) -> float:
    """Fit only to the preceding held-out half-year, with no sign reversal."""
    gaps = choose_pairs(valid).gap.to_numpy()
    returns = realized_pairs(valid).realized_edge.to_numpy()
    denom = gaps @ gaps
    return max(0.0, float(gaps @ returns / denom)) if denom > 0 else 0.0


def screen(pairs: pd.DataFrame, slope: float, cfg: dict) -> pd.DataFrame:
    """One unit on each stock, plus the ETF hedge. Never recycle skipped capital."""
    settings = cfg["screen"]
    sizing = cfg["portfolio"]
    h = pairs.hedge
    days = (pairs.end_date - pairs.forecast_date).dt.days
    trading = (2 + h.abs()) * 2 * settings["cost_bps_per_side"] / 10000
    borrow = (1 + (-h).clip(lower=0)) * days * settings["borrow_rate"] / 365
    gross = (2 + h.abs()).where(pairs.gap.gt(0), 0.0) * sizing["entry_per_stock"]
    total = gross.groupby([pairs.fold, pairs.forecast_date]).transform("sum")
    cap = sizing["max_sleeve_gross"]
    weight = sizing["entry_per_stock"] * cap / total.clip(lower=cap)
    return pairs.assign(
        expected_edge=slope * pairs.gap, cost_hurdle=trading + borrow,
        accepted=pairs.gap.gt(0) & (slope * pairs.gap > trading + borrow),
        entry_weight=weight.where(pairs.gap.gt(0), 0.0),
    )


def orders(pairs: pd.DataFrame, variant: str) -> pd.DataFrame:
    if variant not in {"screened", "all", "replay"}:
        raise ValueError("Unknown portfolio")
    keep = pairs.entry_weight.gt(0)
    if variant == "screened":
        keep &= pairs.accepted
    trade = pairs.loc[keep]
    key = ["fold", "forecast_date"]
    legs = []
    for name, scale in (("long", 1), ("short", -1), ("benchmark", trade.hedge)):
        legs.append(trade[key].assign(symbol=trade[name], weight=trade.entry_weight * scale))
    return pd.concat(legs, ignore_index=True).groupby(key + ["symbol"], as_index=False).weight.sum()


def walk_forward(panel, cfg, study):
    estimator = study["estimator"]
    sample = panel[panel.forecast_date.ge(study["start"])]
    predictions, decisions, fits = [], [], []
    for index in range(study["first_test"], study["last_test"]+1):
        train, valid, test = map(_ordered, fold_parts(sample, index))
        for model in ("A", "B"):
            features = data.features(cfg, estimator, model)
            future = pd.concat([valid[features], test[features]], ignore_index=True)
            scores, diagnostic = fit_scores(train, future, features, estimator, cfg["ranking"])
            slope = calibrate(valid.assign(score=scores[:len(valid)]))
            scored = test[KEYS + ["end_date", "rolling_beta"]].assign(score=scores[len(valid):])
            pairs = screen(choose_pairs(scored), slope, cfg)
            evaluated = scored.assign(actual_return=test.actual_return)
            realized = realized_pairs(evaluated)
            predictions.append(evaluated.assign(model=model))
            decisions.append(pairs.merge(realized, on=GROUP, validate="one_to_one").assign(model=model))
            fits.append({
                "fold": f"fold_{index:02d}", "model": model,
                "train_rows": len(train), "train_last_close": str(train.end_date.max().date()),
                "validation_rows": len(valid), "validation_start": str(valid.forecast_date.min().date()),
                "validation_last_close": str(valid.end_date.max().date()),
                "test_rows": len(test), "test_start": str(test.forecast_date.min().date()),
                "calibration_slope": slope, **diagnostic,
            })
    return pd.concat(predictions, ignore_index=True), pd.concat(decisions, ignore_index=True), fits
