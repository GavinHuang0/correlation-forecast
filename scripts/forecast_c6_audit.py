"""Matched T2 ETF falsifications for the selected v4 semantic overlay.

Run as python -m scripts.forecast_c6_audit. Reads the locked local files
without modifying them. All metrics and improvements use Fisher-z unless
explicitly named otherwise.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.quant_deterministic_news_training_v4 import common, contract, run_long
from scripts.quant_deterministic_news_training_v4.run_final_comparison import paired_bootstrap
from scripts.semantic_news_v4.build_soft_route_features import finite_prior_ewma


RESULTS = Path("experiments/forecast_review/c6")
OUTPUT = Path("outputs/forecast_review/c6")
TARGET = "t2_etf"
END = "target_etf_t2_end_date"
KEYS = list(contract.PANEL_KEYS)
PRED_KEYS = list(contract.PREDICTION_KEYS)
C6 = list(contract.COUPLING_6)
ROLES = ["I", "P", "C"]
ROLE6 = ROLES + ["dI", "dP", "dC"]
SEED = 2943  # Same draws as the published RRES_C6_vs_R0, t2_etf comparison.


def role_features(scope, ledger):
    """Rebuild daily features from the frozen assignments without any scores."""
    keys = ["forecast_date", "stock", "sector"]
    if not ledger.role.isin(ROLES).all() or not ledger.aggregation_weight.gt(0).all():
        raise ValueError("Invalid assignment roles or weights")
    weights = (
        ledger.groupby([*keys, "role"]).aggregation_weight.sum()
        .unstack("role", fill_value=0)
        .reindex(columns=ROLES, fill_value=0)
    )
    shares = weights.div(weights.sum(axis=1), axis=0)
    result = scope[keys].merge(shares, on=keys, how="left", validate="one_to_one")
    result[ROLES] = result[ROLES].fillna(0.0)
    if len(shares) != result[ROLES].sum(axis=1).gt(0).sum():
        raise ValueError("Assignment keys fall outside the news scope")
    result = result.sort_values(["stock", "forecast_date"])
    for role in ROLES:
        prior = result.groupby("stock")[role].transform(finite_prior_ewma)
        result["d" + role] = result[role] - prior
    result["contrast"] = result.C - result.I - result.P
    result["dcontrast"] = result.dC - result.dI - result.dP
    result["target_peer"] = result.I - result.P
    result["dtarget_peer"] = result.dI - result.dP
    return result.sort_index()


def wrong_sector(panel):
    """Rotate alphabetic sector means within date, retaining the market mean."""
    sectors = sorted(panel.sector.unique())
    if len(sectors) < 2:
        raise ValueError("Wrong-sector control requires multiple sectors")
    donor = dict(zip(sectors, sectors[1:] + sectors[:1]))
    by_sector = panel.groupby(["forecast_date", "sector"])[C6].mean()
    keys = pd.MultiIndex.from_arrays([panel.forecast_date, panel.sector.map(donor)])
    if not keys.isin(by_sector.index).all():
        raise ValueError("Missing same-day sector donor")
    return by_sector.loc[keys].reset_index(drop=True)


def load_inputs(protocol):
    panel, _ = common.load_panel(protocol, "RRES-C6")
    base, _ = common.load_long_base(protocol, panel)
    base = base.loc[base.target.eq(TARGET)].copy()
    saved = pd.read_parquet(contract.QUANT_V2_PREDICTIONS_PATH)
    ensemble = saved[saved.model.eq("elastic_xgboost_ensemble")].copy()
    ensemble["forecast_date"] = pd.to_datetime(ensemble["forecast_date"])
    matched = base.merge(
        ensemble[[*PRED_KEYS, "predicted_fisher_z", "actual_fisher_z"]],
        on=PRED_KEYS, suffixes=("", "_ensemble"), validate="one_to_one", how="left",
    )
    if not np.array_equal(matched.actual_fisher_z, matched.actual_fisher_z_ensemble):
        raise ValueError("Ensemble and XGBoost outcomes differ")
    bound = protocol["source_artifacts"]["v4_panel_manifest"]
    joined = common.load_json(common.verify_artifact(bound, label="v4 manifest"))
    daily = common.load_json(common.verify_artifact(joined["inputs"]["daily_manifest"], label="daily"))
    common.verify_artifact(daily["inputs"]["builder"], label="EWMA implementation")
    path = common.verify_artifact(daily["inputs"]["selected_assignments"], label="K16 assignments")
    ledger = pd.read_parquet(path, columns=[
        "forecast_date", "target_ticker", "sector", "role", "aggregation_weight",
    ]).rename(columns={"target_ticker": "stock"})
    ledger["forecast_date"] = pd.to_datetime(ledger.forecast_date)
    roles = role_features(panel, ledger)
    if not np.array_equal(roles[ROLES].sum(axis=1).eq(0), panel.lsoft_observed_no_selected_article):
        raise ValueError("Role-only support differs from C6")
    extras = panel[[*KEYS, END]].copy()
    contrasts = ["contrast", "dcontrast", "target_peer", "dtarget_peer"]
    extras[ROLE6 + contrasts] = roles[ROLE6 + contrasts]
    blocks = {
        "c6": C6, "quality": list(contract.QUALITY_ONLY_5),
        "intercept": ["constant"], "calibration": ["_base_fisher_z"],
        "contrast": contrasts[:2], "roles": ROLE6, "roles_c6": ROLE6 + C6,
        "contrasts": contrasts, "contrasts_c6": contrasts + C6,
    }
    extras["constant"] = 1.0
    variants = {"wrong_sector": wrong_sector(panel), "date_mean": panel.groupby("forecast_date")[C6].transform("mean")}
    for name, key in (("stale20", "L20"), ("wrong_stock", "WS"), ("permuted", "PERM")):
        control, _ = common.load_panel(protocol, "C-RRES-L19-" + key)
        if not control[KEYS].equals(panel[KEYS]):
            raise ValueError("Control keys differ")
        variants[name] = control[C6]
    for name, block in variants.items():
        blocks[name] = [f"{name}_{i}" for i in range(len(C6))]
        extras[blocks[name]] = block
    frame = matched.merge(extras, how="left", on=KEYS, validate="one_to_one")
    if frame[END].isna().any() or frame[END].max() > pd.Timestamp("2026-06-30"):
        raise ValueError("Unknown or post-sample label end")
    return frame, blocks


def checked_split(frame, fold):
    train, validation, test, _ = common.long_split(frame, TARGET, fold)
    for past, future in ((train, validation), (validation, test)):
        if past[END].isna().any() or past[END].max() >= future.forecast_date.min():
            raise ValueError("T2 outcome crosses a split boundary")
    return train, validation, test


def mature_bias(frame, window=63):
    """Trailing mean of daily errors whose five-session labels have closed."""
    daily = frame.groupby(END)["_residual_fisher_z"].mean().sort_index()
    # Side 'left' excludes today's closing prices even on an outcome end date.
    idx = daily.index.searchsorted(frame.forecast_date, side="left")
    trailing = daily.rolling(window).mean().to_numpy()
    return np.where(idx >= window, trailing[idx - 1], np.nan)


def drift_control(validation, test, grid):
    """Tune shrinkage only on the previous fold, with online or fixed inputs."""
    scales = np.asarray(grid, dtype=float)
    errors = validation["_residual_fisher_z"].to_numpy()
    choices = {}
    for name in ("online63", "fixed63"):
        v = validation["mature_bias"].to_numpy()
        t = test["mature_bias"].to_numpy()
        if name == "fixed63":
            v = np.full_like(v, v[validation.forecast_date.argmin()])
            t = np.full_like(t, t[test.forecast_date.argmin()])
        mse = ((errors[:, None] - v[:, None] * scales) ** 2).mean(axis=0)
        if not np.isfinite(mse).all():
            raise ValueError("Insufficient history for bias correction")
        scale = float(scales[np.argmin(mse)])
        choices[name] = (test["_base_fisher_z"].to_numpy() + scale * t, scale)
    return choices


def fit_anchor(frame, blocks, protocol, anchor):
    base = frame.copy()
    base["_base_fisher_z"] = base[anchor]
    base["_residual_fisher_z"] = base["_actual_fisher_z"] - base["_base_fisher_z"]
    base["mature_bias"] = mature_bias(base)
    predictions, settings = [], {}
    for fold in contract.LONG_TEST_FOLDS:
        train, validation, test = checked_split(base, fold)
        out = test[[*PRED_KEYS, "actual_fisher_z", "actual_correlation"]].copy()
        out["base"] = test["_base_fisher_z"]
        out["no_news"] = test.lsoft_observed_no_selected_article
        settings[fold] = {}
        grid = protocol["model_tuning"]["residual_correction_shrinkage_grid"]
        for name, (prediction, scale) in drift_control(validation, test, grid).items():
            out[name] = prediction
            settings[fold][name] = {"correction_shrinkage": scale}
        for name, features in blocks.items():
            bundle = "RCAL" if name == "calibration" else "RRES-C6"
            _, predicted, params, _, _ = run_long._fit_one_split(
                bundle, train, validation, test, features, protocol
            )
            out[name] = predicted
            settings[fold][name] = params
        predictions.append(out)
    out = pd.concat(predictions, ignore_index=True)
    if not np.isfinite(out[["base", "online63", "fixed63", *blocks]].to_numpy()).all():
        raise ValueError("Non-finite forecast")
    return out, settings


def components(frame, column):
    """Orthogonal MSE terms for fold, date within fold, sector and stock."""
    error = frame.actual_fisher_z - frame[column]
    fold = error.groupby(frame.fold).transform("mean")
    date = error.groupby(frame.forecast_date).transform("mean")
    sector = error.groupby([frame.forecast_date, frame.sector]).transform("mean")
    return {key: float((values**2).mean()) for key, values in (
        ("fold_mean", fold), ("date_within_fold", date - fold),
        ("sector_within_date", sector - date), ("stock_within_sector", error - sector)
    )}


def compare(frame, candidate, reference):
    """Paired reduction in MSE. Treat floating-point differences as ties."""
    daily = frame[["fold", "forecast_date"]].copy()
    daily["candidate_sse"] = (frame.actual_fisher_z - frame[candidate]) ** 2
    daily["base_sse"] = (frame.actual_fisher_z - frame[reference]) ** 2
    daily["rows"] = 1
    daily = daily.groupby(["fold", "forecast_date"]).sum().reset_index()
    if not daily.rows.eq(30).all():
        raise ValueError("Incomplete evaluation date")
    stats = paired_bootstrap(daily, seed=SEED)
    folds = daily.groupby("fold").sum(numeric_only=True)
    gains = 1 - folds.candidate_sse / folds.base_sse
    lower, upper = stats["incremental_mse_r2_bootstrap_95pct"]
    return {
        "candidate": candidate, "reference": reference,
        "gain": stats["incremental_mse_r2"], "lower": lower, "upper": upper,
        "wins": int((gains > 1e-12).sum()),
        "pass": bool(stats["incremental_mse_r2"] > 1e-12
                     and stats["mean_squared_loss_delta_bootstrap_95pct"][1] < -1e-12
                     and (gains > 1e-12).sum() >= 3),
        **gains.to_dict(),
    }


def omission_sensitivity(pred, label):
    """Omit one half-year from evaluation, keeping all prior fits frozen."""
    names = ["base", "quality", "stale20", "permuted", "intercept", "contrasts", "wrong_sector"]
    errors = pred[["c6", *names]].sub(pred.actual_fisher_z, axis=0)
    sse = errors.pow(2).groupby(pred.fold).sum()
    retained = sse.rsub(sse.sum(), axis=1)
    gains = 1 - retained[names].rdiv(retained.c6, axis=0)
    gains.index.name = "omitted_fold"
    gains.insert(0, "anchor", label)
    return gains.reset_index()


@threadpool_limits.wrap(limits=1)
def main():
    protocol = common.load_protocol()
    frame, blocks = load_inputs(protocol)
    canonical, _ = common.load_completed_bundle("RRES-C6")
    canonical = canonical[canonical.target.eq(TARGET)].copy()
    canonical["forecast_date"] = pd.to_datetime(canonical.forecast_date)
    forecasts, comparisons, losses, diagnostics = {}, [], [], []
    metrics = {"seed": SEED, "features": blocks, "protocol_sha256": common.sha256_file(contract.PROTOCOL_PATH)}
    test = frame[frame.fold.isin(contract.LONG_TEST_FOLDS)]
    spread = test.groupby(["forecast_date", "sector"])[C6]
    metrics["max_c6_range_within_sector_date"] = float((spread.max() - spread.min()).to_numpy().max())
    controls = [*blocks, "fixed63", "online63"]
    for label, col in (("xgb", "predicted_fisher_z"), ("ensemble", "predicted_fisher_z_ensemble")):
        pred, settings = fit_anchor(frame, blocks, protocol, col)
        common.validate_matched_prediction_rows(pred, canonical)
        if label == "xgb":
            archived = canonical.set_index(PRED_KEYS).loc[pred.set_index(PRED_KEYS).index]
            gap = float(np.max(np.abs(archived.predicted_fisher_z.to_numpy() - pred.c6.to_numpy())))
            if gap > 1e-10:
                raise ValueError(f"Cannot reproduce v4 C6 predictions, maximum gap {gap}")
            metrics["max_archived_xgb_gap"] = gap
        forecasts[label] = pred
        metrics[label] = {
            "rows": len(pred), "dates": pred.forecast_date.nunique(),
            "max_wrong_stock_gap": float((pred.c6 - pred.wrong_stock).abs().max()),
        }
        common.atomic_json(OUTPUT / f"{label}_settings.json", settings)
        common.atomic_parquet(OUTPUT / f"{label}_predictions.parquet", pred)
        for fold, rows in pred.groupby("fold"):
            delta = rows.c6 - rows.base
            empty = rows.no_news.eq(1)
            diagnostics.append({
                "anchor": label, "fold": fold, "rows": len(rows),
                "bias_actual_minus_base": (rows.actual_fisher_z - rows.base).mean(),
                "c6_mean": delta.mean(), "c6_sd": delta.std(),
                "no_news": int(empty.sum()),
                "max_abs_roles_empty": (rows.roles - rows.base)[empty].abs().max(),
                "max_abs_contrasts_empty": (rows.contrasts - rows.base)[empty].abs().max(),
            })
        for name in ["base", *controls]:
            losses.append({
                "anchor": label, "model": name,
                "z_rmse": np.sqrt(((pred.actual_fisher_z - pred[name])**2).mean()),
                "rho_rmse": np.sqrt(((pred.actual_correlation - np.tanh(pred[name]))**2).mean()),
                **components(pred, name),
            })
        pairs = [(name, "base") for name in controls]
        pairs += [("c6", name) for name in controls if name != "c6"]
        pairs += [("roles_c6", "roles"), ("contrasts_c6", "contrasts")]
        for candidate, reference in pairs:
            comparisons.append({"anchor": label, **compare(pred, candidate, reference)})
    cross = forecasts["xgb"].merge(
        forecasts["ensemble"][PRED_KEYS + ["base", "c6"]].rename(columns={"base": "ensemble", "c6": "ensemble_c6"}),
        on=PRED_KEYS, validate="one_to_one",
    )
    for candidate, reference in (("c6", "ensemble"), ("base", "ensemble"), ("c6", "ensemble_c6")):
        comparisons.append({"anchor": "xgb", **compare(cross, candidate, reference)})
    common.atomic_json(RESULTS / "audit.json", metrics)
    omissions = pd.concat([omission_sensitivity(pred, label) for label, pred in forecasts.items()])
    common.atomic_text(RESULTS / "omissions.csv", omissions.to_csv(index=False, float_format="%.12g", lineterminator="\n"))
    for name, rows in (("comparisons", comparisons), ("losses", losses), ("diagnostics", diagnostics)):
        results = pd.DataFrame(rows)
        common.atomic_text(RESULTS / f"{name}.csv", results.to_csv(index=False, float_format="%.12g", lineterminator="\n"))
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()
