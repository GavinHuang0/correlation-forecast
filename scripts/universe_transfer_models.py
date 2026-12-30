"""Frozen transfer of the T2 ETF ensemble and v9 linear spread rankers.

fit_correlation() fits the original 56 raw inputs on quant v2. predict_correlation()
requires those columns plus stock, asof_session and forecast_date. Pass the result as
predicted_correlation to predict_spread(). Its remaining inputs are the pre-open
columns of the v3 fixed panel, excluding derived interactions and forecast changes.
The only forward column used for selection is the scheduled fifth close's date.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from scripts import continuous_spread_data as data
from scripts import continuous_spread_rank as rank
from scripts import matched_spread_rank as calibration
from scripts import sector_risk_rank as allocation
from scripts import sector_selection as selection
from scripts.correlation_training import run_rung_03 as ensemble
from scripts.correlation_training import training_common as common


T2 = next(spec for spec in common.target_specs() if spec.name == "t2_etf")
CORRELATION_FEATURES = ensemble.final_features(T2)
FOLD = {
    "name": "fold_14", "train_start": "2017-12-28", "train_end": "2025-12-31",
    "validation_start": "2026-01-01", "validation_end": "2026-06-30",
    "test_start": "2026-07-01", "test_end": "2026-12-31",
}
ARCHIVE = Path("outputs/spread_return/v3/fixed_panel.parquet")


def _locked(version):
    path = Path(f"config/spread_return_v{version}.json")
    data._verify(path, path.with_suffix(".sha256").read_text().split()[0])
    return json.loads(path.read_bytes())


def _validate_dates(frame, fold):
    common.validate_panel_information_set(frame)
    if frame.empty or not frame.forecast_date.between(fold["test_start"], fold["test_end"]).all():
        raise ValueError("Expected only the designated evaluation dates")
    if "fold" in frame and not frame.fold.eq(fold["name"]).all():
        raise ValueError("Incorrect evaluation fold")


@dataclass(frozen=True)
class CorrelationFit:
    tree: XGBRegressor
    linear: Pipeline
    tree_weight: float
    fold: dict


def _fit_ensemble(panel, protocol, fold, device):
    """Original v2 rung 3 search, restricted to T2 ETF and one historical split."""
    common.validate_panel_information_set(panel)
    features = list(CORRELATION_FEATURES)
    common.validate_feature_columns(features)
    transformed = common.apply_fixed_log1p_transforms(panel, features)
    masks = common.split_masks(transformed, T2, fold)
    train, valid = (transformed.loc[masks[k]] for k in ("train", "validation"))
    if train.empty or valid.empty or masks["test"].any():
        raise ValueError("Expected disjoint historical training and validation data only")
    joined = pd.concat([train, valid], ignore_index=True)
    y = T2.response_column
    actual = valid[y].to_numpy(float)
    settings = protocol["rung_3"]
    trials, predictions = [], []
    for config in settings["candidate_configs"]:
        tree = ensemble.xgb_model(config, n_estimators=settings["n_estimators"],
                                  early_stopping_rounds=settings["early_stopping_rounds"], device=device)
        tree.fit(train[features], train[y], eval_set=[(valid[features], valid[y])], verbose=False)
        prediction = tree.predict(valid[features])
        trials.append({"config": config, "rounds": int(tree.best_iteration) + 1,
                       "validation_mse": common.mse(actual, prediction)})
        predictions.append(prediction)
    best = min(range(len(trials)), key=lambda i: trials[i]["validation_mse"])
    tree_prediction = predictions[best]
    chosen = trials[best]
    params, _ = common.select_linear_hyperparameters(
        "elastic_net", train, valid, features, y, alpha_grid=protocol["linear_alpha_grid"],
        l1_ratios=protocol["elastic_net_l1_ratio_grid"])
    linear = common.linear_pipeline("elastic_net", **params)
    linear.fit(train[features], train[y])
    linear_prediction = linear.predict(valid[features])
    weights = [{"tree_weight": w, "validation_mse": common.mse(
        actual, w * tree_prediction + (1 - w) * linear_prediction
    )} for w in settings["ensemble_weights_on_xgboost"]]
    weight = min(weights, key=lambda row: row["validation_mse"])["tree_weight"]

    # Only the upstream ensemble refits on training plus validation.
    final = ensemble.xgb_model(chosen["config"], n_estimators=chosen["rounds"],
                               early_stopping_rounds=None, device=device)
    final.fit(joined[features], joined[y], verbose=False)
    if device == "cuda" and not ensemble.booster_uses_cuda(final):
        raise RuntimeError("Requested CUDA fit ran on a different device")
    linear = common.linear_pipeline("elastic_net", **params)
    linear.fit(joined[features], joined[y])
    audit = {
        "fold": fold, "target": T2.name, "device": device, "features": features,
        "train_rows": len(train), "validation_rows": len(valid), "final_rows": len(joined),
        "train_last_label": str(train[T2.target_end_column].max().date()),
        "validation_last_label": str(valid[T2.target_end_column].max().date()),
        "tree_candidates": trials, "chosen_tree": chosen, "elastic_net": params,
        "validation_weights": weights, "tree_weight": weight,
    }
    return CorrelationFit(final, linear, weight, fold), audit


def fit_correlation(device="cpu"):
    """Use the archived quant v2 CPU setting, tune on H1 and refit through June 30."""
    source = _locked(1)
    for name in ("quant_panel", "quant_protocol"):
        data._verify(Path(source["inputs"][name]), source["sha256"][name])
    protocol = common.load_protocol(Path(source["inputs"]["quant_protocol"]))
    panel = common.load_panel(Path(source["inputs"]["quant_panel"]))
    fitted, audit = _fit_ensemble(panel, protocol, FOLD, device)
    audit["panel_sha256"] = source["sha256"]["quant_panel"]
    return fitted, audit


def predict_correlation(fitted, frame):
    """Predict raw correlations in input row order without checking any realized labels."""
    _validate_dates(frame, fitted.fold)
    inputs = frame[list(CORRELATION_FEATURES)]
    if inputs[list(T2.core_features)].isna().any().any() or np.isinf(inputs.to_numpy(float)).any():
        raise ValueError("Incomplete core or invalid correlation features")
    x = common.apply_fixed_log1p_transforms(inputs, CORRELATION_FEATURES)
    w = fitted.tree_weight
    z = w * fitted.tree.predict(x) + (1 - w) * fitted.linear.predict(x)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite correlation forecast")
    return common.fisher_to_correlation(z)


@dataclass(frozen=True)
class SpreadFit:
    parameters: dict
    fold: dict


def _fit_spread(panel, cfg, fold):
    """Use the archived six-name training groups and the latest disjoint calibration."""
    start = cfg["studies"]["primary"]["start"]
    train = rank._ordered(panel[panel.forecast_date.between(start, fold["train_end"])])
    valid = rank._ordered(panel[panel.forecast_date.between(fold["validation_start"],
                                                            fold["validation_end"])])
    for rows, stop in ((train, fold["train_end"]), (valid, fold["validation_end"])):
        common.validate_panel_information_set(rows)
        if not rows.end_date.le(stop).all() or not rows.forecast_date.lt(rows.end_date).all():
            raise ValueError("A spread label crosses the fit boundary")

    settings, diagnostics = {}, []
    for model in "AB":
        features = data.features(cfg, "pairwise_logit", model) + cfg["predictors"]["extra"]
        medians = train[features].median()
        if not np.isfinite(medians).all():
            raise ValueError("Missing historical feature median")
        x, z = (part[features].fillna(medians) for part in (train, valid))
        fits = {}
        record = {"fold": fold["name"], "model": model, "train_start": train.forecast_date.min(),
                  "train_end": train.end_date.max(), "valid_start": valid.forecast_date.min(),
                  "valid_end": valid.end_date.max(), "train_rows": len(train), "valid_rows": len(valid)}
        for part in calibration.COMPONENTS:
            label = part + "_target"
            raw, details = rank.fit_scores(x.assign(actual_return=train[label]), z, features,
                                           "pairwise_logit", cfg["ranking"])
            scale, edge = calibration.validation_stats(valid, raw, label)
            record[part + "_scale"] = float(scale)
            record[part + "_edge"] = float(edge)
            fits[part] = details
        edges = [record["day_edge"], record["night_edge"]]
        record["recent_weight"] = float(calibration.day_weight([edges], 0.))
        record["recent_fallback"] = max(edges) <= 0.
        settings[model] = {"medians": medians.to_dict(), "fits": fits,
                           "scales": {p: record[p + "_scale"] for p in calibration.COMPONENTS},
                           "recent_weight": record["recent_weight"]}
        diagnostics.append(record)
    audit = {"fold": fold, "training_start": start, "train_rows": len(train),
             "validation_rows": len(valid), "models": settings}
    return SpreadFit(settings, fold), pd.DataFrame(diagnostics), audit


def fit_spread():
    """Return frozen A/B logit coefficients, latest calibration and fit details."""
    cfg = _locked(2)
    cfg["predictors"] = _locked(3)["predictors"]
    source = _locked(4)["source"]
    manifest = Path(source["manifest"])
    data._verify(manifest, source["manifest_sha256"])
    digest = json.loads(manifest.read_bytes())["sha256"][ARCHIVE.as_posix()]
    data._verify(ARCHIVE, digest)
    fitted, stats, audit = _fit_spread(pd.read_parquet(ARCHIVE), cfg, FOLD)
    audit["panel_sha256"] = digest
    return fitted, stats, audit


def predict_spread(fitted, frame):
    """Apply linear pairwise scores to sectors of arbitrary size, without retraining."""
    _validate_dates(frame, fitted.fold)
    entry = rank.KEYS + ["end_date", "rolling_beta"]
    if (frame[entry].isna().any().any() or not frame.end_date.le(fitted.fold["test_end"]).all()
            or not frame.end_date.gt(frame.forecast_date).all()):
        raise ValueError("Invalid scheduled entry or exit")
    block = frame.sort_values(rank.GROUP + ["stock"], ignore_index=True)
    groups = block.groupby(rank.GROUP)
    if groups.size().min() < 2 or not groups.benchmark.nunique().eq(1).all():
        raise ValueError("Need two or more stocks and one ETF per sector-date")
    change = block.predicted_correlation - block.persistence_correlation
    block = block.assign(predicted_correlation_change=change,
                         divergence_x_persistence=block.return_divergence * block.persistence_correlation,
                         divergence_x_change=block.return_divergence * change)
    if not np.isfinite(block[["rolling_beta", "persistence_correlation", "predicted_correlation"]]).all().all():
        raise ValueError("Missing beta or correlation input")
    result = []
    for model, config in fitted.parameters.items():
        scores = block[entry].assign(model=model, recent_weight=config["recent_weight"])
        for part, details in config["fits"].items():
            names = details["features"]
            values = block[names].fillna(config["medians"])
            centered = values - values.groupby([block[g] for g in rank.GROUP]).transform("mean")
            raw = (centered.to_numpy(float) / np.asarray(details["scale"])) @ details["coefficients"]
            if not np.isfinite(raw).all():
                raise ValueError("Nonfinite rank score")
            scale = config["scales"][part]
            scores[part + "_raw"] = raw
            scores[part + "_std"] = raw / scale if scale else 0.
        result.append(scores)
    return pd.concat(result, ignore_index=True)


def candidates(scores, calibration, unit, cfg):
    """Reproduce v5 expected-net sector ranking and v6 top-three entry sizes."""
    by = ["model", *rank.GROUP]
    keys = ["fold", "model", "day_edge", "night_edge"]
    signals = scores.merge(calibration[keys], on=["fold", "model"], how="left", validate="many_to_one")
    signals = signals.sort_values([*by, "stock"], ignore_index=True)
    w = signals.recent_weight
    signals["signal"] = w * signals.day_std + (1 - w) * signals.night_std
    signals["score"] = (signals.day_std * signals.day_edge.clip(lower=0.)
                        + signals.night_std * signals.night_edge.clip(lower=0.))
    groups = signals.groupby(by).signal
    top = signals.loc[groups.idxmax()].reset_index(drop=True)
    bottom = signals.loc[groups.idxmin()].reset_index(drop=True)
    if top.stock.eq(bottom.stock).any():
        raise ValueError("An entirely tied ranking prevents matched entries")
    h = bottom.rolling_beta - top.rolling_beta
    picks = top[by + ["benchmark", "end_date"]].assign(
        variant="recent", accepted=True, long=top.stock, short=bottom.stock, hedge=h,
        entry_weight=unit / (2 + h.abs()))
    pairs = selection.opportunities(picks, signals, calibration, cfg)
    pairs = pairs.assign(rank_net=pairs["rank"])
    return pairs.assign(size_net=allocation.allocate(pairs, unit, ["net"])["net"])
