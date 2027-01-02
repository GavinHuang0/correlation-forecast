"""Test Core22 input scaling and lagged regular-session correlations for five-session peers.

Use the frozen v2 masks, preprocessing, alpha search and refit procedure for both
feature sets. Fold 03 onward is saved for an earlier sensitivity study and
calibration fitting from late 2022. The main test covers folds 09 through 13. These are
previously examined data. A gain need not isolate one cause of a bias because
transforming inputs changes their leverage, imputation and Lasso selection.
The three additional features are rolling correlations over the past 1, 5 and
21 regular sessions, computed in build_targets.py from shifted components.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import earnings_calendar_experiment as ex
from scripts.correlation_training import training_common as core

PROTOCOL = Path("config/quant_training_protocol_v2.json")
RESULTS = Path("experiments/earnings_calendar/peer_bias/core")
OUTPUT = Path("outputs/earnings_calendar/peer_bias/core")
KEYS = ["fold", "forecast_date", "sector", "stock"]
TARGET = "t2_loo"
MATCHED = "fisher_lasso_original_alpha"
RTH = ["loo_rth_rc_d", "loo_rth_rc_w", "loo_rth_rc_m"]
MODELS = ["raw_ols", "raw_lasso", "fisher_ols", "fisher_lasso", MATCHED,
          "rth_ols", "rth_lasso", "fisher_rth_ols", "fisher_rth_lasso"]


def refit(panel, spec, protocol):
    """Apply atanh per observation before fold-local imputation."""
    core22 = list(spec.core_features)
    core25 = core22 + RTH
    core.validate_panel_information_set(panel)
    core.validate_feature_columns(core25)
    if len(core22) != 22 or panel[core25].abs().gt(1).any().any():
        raise ValueError("Expected 22 core and 3 lagged regular-session correlation features")
    response = spec.response_column
    cols = [*core25, response]
    raw = panel[cols]
    fisher = raw.copy()
    fisher[core25] = core.correlation_to_fisher(raw[core25])
    frames, records = [], []
    for fold in protocol["folds"]:
        name = fold["name"]
        if name < "fold_03":
            continue
        masks = core.split_masks(panel, spec, fold)
        train, valid, test = (masks[k] for k in ("train", "validation", "test"))
        train_end = panel.loc[train, spec.target_end_column].max()
        valid_end = panel.loc[valid, spec.target_end_column].max()
        test_start = panel.loc[test, "forecast_date"].min()
        if not train_end < panel.loc[valid, "forecast_date"].min() <= valid_end < test_start:
            raise ValueError(f"Overlapping label periods in {name}")
        output = panel.loc[test, [*KEYS[1:], response, spec.correlation_column]].rename(
            columns={response: "actual_fisher_z", spec.correlation_column: "actual_correlation"}
        )
        output["fold"] = name
        output["target"] = TARGET
        selected = {}
        for label, inputs, features in [("raw", raw, core22), ("fisher", fisher, core22),
                                        ("rth", raw, core25), ("fisher_rth", fisher, core25)]:
            # The v2 runner drops any five-session labels straddling a split,
            # including at the boundary between training and validation.
            history = pd.concat([inputs.loc[train], inputs.loc[valid]], ignore_index=True)
            best, _ = core.select_linear_hyperparameters(
                "lasso", inputs.loc[train], inputs.loc[valid], features, response,
                alpha_grid=protocol["linear_alpha_grid"],
            )
            selected[label] = best
            for kind, params in [("ols", None), ("lasso", best)]:
                predicted, _ = core.fit_predict_linear(
                    kind, history, inputs.loc[test], features, response, params
                )
                output[f"{label}_{kind}"] = predicted
            if label == "fisher":
                # Hold the historical validation choice fixed to separate
                # feature curvature from changes in selected penalty.
                output[MATCHED], _ = core.fit_predict_linear(
                    "lasso", history, inputs.loc[test], features, response, selected["raw"]
                )
            records.append(dict(fold=name, inputs=label, train_rows=train.sum(),
                                validation_rows=valid.sum(), test_rows=test.sum(),
                                lasso_alpha=best["alpha"], last_train_end=train_end,
                                last_validation_end=valid_end, first_test=test_start))
        frames.append(output)
    pred = pd.concat(frames, ignore_index=True)
    if pred.duplicated(KEYS).any() or not np.isfinite(pred[MODELS].to_numpy()).all():
        raise ValueError("Invalid predictions")
    return pred, pd.DataFrame(records)


def verify_archive(pred, archive):
    """Verify labels, keys and both original fits before writing any results."""
    checked = pred.set_index(KEYS).sort_index()
    maximum = {}
    for kind in ("ols", "lasso"):
        old = pd.read_parquet(archive, filters=[
            ("target", "=", TARGET), ("model", "=", "core22_" + kind),
            ("fold", "in", list(pred.fold.unique())),
        ]).set_index(KEYS).sort_index()
        cols = ["actual_fisher_z", "actual_correlation", "predicted_fisher_z"]
        new = checked.rename(columns={"raw_" + kind: "predicted_fisher_z"})
        pd.testing.assert_frame_equal(new[cols], old[cols], rtol=1e-9, atol=1e-10)
        maximum[kind] = (new.predicted_fisher_z - old.predicted_fisher_z).abs().max()
    return maximum


def check_regular_session_lags(panel, calendar):
    """Ex-post timing check where complete historical labels are reconstructible.

    Fill missing sessions with NaN before shifting, so a gap cannot move the
    clock. These recomputed values never enter the regression or replace data.
    """
    sessions = pd.DatetimeIndex(s["date"] for s in json.loads(calendar.read_bytes())["sessions"])
    if not sessions.is_monotonic_increasing or not sessions.is_unique:
        raise ValueError("Invalid exchange dates")

    def wide(name):
        return panel.pivot(index="forecast_date", columns="stock", values=name).reindex(sessions)

    fields = ["realized_covariance", "stock_realized_variance", "benchmark_realized_variance"]
    past = [wide("target_loo_t1_" + field).shift(1) for field in fields]
    audit = {}
    for name, length in zip(RTH, (1, 5, 21), strict=True):
        cov, stock, peer = (values.rolling(length).sum() for values in past)
        delta = (wide(name) - cov / np.sqrt(stock * peer)).abs()
        count = int(delta.count().sum())
        maximum = float(delta.max().max())
        if not count or maximum > 1e-9:
            raise ValueError(f"Lagged feature mismatch for {name}")
        audit[name] = dict(comparable_rows=count, max_abs_difference=maximum)
    return audit


def diagnostics(test):
    """Report both prediction scales and fixed low/high bands of the active forecast."""
    subsets = [("all", "all", test)]
    for col in ("sector", "fold"):
        subsets.extend((col, value, group) for value, group in test.groupby(col))
    bands = pd.cut(test.raw_lasso, [-np.inf, .5, 1., np.inf], right=False)
    subsets.extend(("raw_lasso_z", str(value), group) for value, group in test.groupby(bands, observed=True))
    rows = []
    for key, value, group in subsets:
        for model in MODELS:
            error = group[model] - group.actual_fisher_z
            raw = np.tanh(group[model]) - group.actual_correlation
            rows.append(dict(split=key, value=value, model=model, rows=len(group),
                             z_bias=error.mean(), z_rmse=np.sqrt(error.pow(2).mean()),
                             rho_bias=raw.mean(), rho_rmse=np.sqrt(raw.pow(2).mean())))
    return pd.DataFrame(rows)


def main():
    protocol = core.load_protocol(PROTOCOL)
    paths = core.resolve_training_paths(protocol)
    archive = paths.output_root / "rung_01" / "predictions.parquet"
    spec = next(s for s in core.target_specs() if s.name == TARGET)
    panel = core.load_panel(paths.panel)
    pred, training = refit(panel, spec, protocol)
    differences = verify_archive(pred, archive)
    timing = check_regular_session_lags(panel, paths.dcc_calendar)
    test = pred[pred.fold.isin(ex.contract.LONG_TEST_FOLDS)]
    pairs = [("fisher_ols", "raw_ols"), ("fisher_lasso", "raw_lasso"),
             ("raw_ols", "raw_lasso"), ("fisher_ols", "fisher_lasso"),
             (MATCHED, "raw_lasso"), ("fisher_lasso", MATCHED)]
    for kind in ("ols", "lasso"):
        pairs.extend([(f"rth_{kind}", f"raw_{kind}"),
                      (f"fisher_rth_{kind}", f"fisher_{kind}"),
                      (f"fisher_rth_{kind}", f"rth_{kind}"),
                      (f"fisher_rth_{kind}", f"raw_{kind}")])
    scores = pd.DataFrame(ex.scores(test, pairs, "2024H1-2026H1"))
    early = pred[pred.fold.isin(ex.EARLY_FOLDS)]
    earlier_scores = pd.DataFrame(ex.scores(early, pairs, "2021H1-2023H2"))
    bias = diagnostics(test)
    # The fixed-penalty ablation is diagnostic only. Downstream experiments
    # consume the eight models fitted using the original tuning procedure.
    ex.common.atomic_parquet(OUTPUT / "predictions.parquet", pred.drop(columns=MATCHED))
    for name, frame in [("scores", scores), ("earlier", earlier_scores), ("diagnostics", bias), ("training", training)]:
        ex.common.atomic_text(RESULTS / f"{name}.csv", frame.to_csv(
            index=False, lineterminator="\n", float_format="%.9f"))
    ex.common.atomic_json(RESULTS / "audit.json", {
        "input_sha256": {p.as_posix(): ex.common.sha256_file(p)
                         for p in (PROTOCOL, paths.panel, paths.dcc_calendar, archive)},
        "maximum_absolute_replay_difference": differences,
        "regular_session_reconstruction": timing,
        "core_features": list(spec.core_features),
        "rth_added_features": RTH,
        "input_transform": "atanh after clipping at +/-0.995, missing inputs preserved",
        "bias_direction": "prediction minus realization",
        "intervals": "pointwise 95%, 2000 paired 10-date blocks within half-years",
    })
    print(scores.round(5).to_string(index=False))
    print(bias[bias.split.eq("all")].round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
