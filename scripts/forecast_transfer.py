"""Experiment 1. Paired v2 refits with regular and overnight correlation histories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import transfer_history as hist
from scripts.correlation_training import run_rung_03 as rung, training_common as core
from scripts.quant_deterministic_news_training_v4 import common

ROOT = Path("experiments/forecast_transfer")
OUT = Path("outputs/forecast_transfer")
PROTOCOL = Path("config/quant_training_protocol_v2.json")
CONF = core.load_protocol(PROTOCOL)
PATHS = core.resolve_training_paths(CONF)
RUNG = PATHS.output_root / "rung_03"
KEYS = ["forecast_date", "sector", "stock"]
INDEX = ["fold", *KEYS]
LABELS = ["actual_fisher_z", "actual_correlation"]
TARGETS = ("t2_etf", "t1_etf", "t1_loo")
BLOCKS = ("orig", "fisher", "short", "brief", "regular", "both", "night")
KINDS = ("tree", "enet", "mix", "lasso")


def csv(path, rows):
    common.atomic_text(path, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n", float_format="%.10f"))


def load():
    p = core.load_panel(PATHS.panel)
    core.validate_panel_information_set(p)
    features = pd.read_parquet(hist.OUTPUT)
    joined = p.merge(features, how="left", validate="one_to_one", on=KEYS, indicator=True)
    if not joined._merge.eq("both").all() or len(joined) != len(features):
        raise ValueError("Lag coverage differs from v2")
    return joined.drop(columns="_merge")


def matrices(panel, spec):
    """Keep the continuous context intact. Fisher-transform correlations only."""
    orig = list(rung.final_features(spec))
    reg = hist.rth_names(spec.benchmark)
    night = hist.overnight_names(spec.benchmark)
    short = [reg[i] for i in (0, 1, 3)]
    blocks = dict(orig=[], fisher=[], short=short, brief=short, regular=reg, both=reg, night=reg+night)
    raw = core.apply_fixed_log1p_transforms(panel, orig)
    scaled = raw.copy()
    corrs = [*spec.core_features, *reg, *night[:-2]]
    if raw[corrs].abs().gt(1.0000001).any().any():
        raise ValueError("Invalid correlation feature")
    scaled[corrs] = core.correlation_to_fisher(raw[corrs])
    return {b: (scaled if b in ("fisher", "brief", "both", "night") else raw,
                orig + extra, [*spec.core_features, *extra]) for b, extra in blocks.items()}


def partitions(panel, spec, fold):
    m = core.split_masks(panel, spec, fold)
    tr, va, te = (panel.index[m[k]] for k in ("train", "validation", "test"))
    end = panel[spec.target_end_column or "forecast_date"]
    if not end[tr].max() < panel.forecast_date[va].min() <= end[va].max() < panel.forecast_date[te].min():
        raise ValueError("Overlapping or empty forecast partitions")
    return tr, va, te


def frame(panel, spec, te, name):
    f = panel.loc[te, [*KEYS, spec.response_column, spec.correlation_column]].rename(
        columns=dict(zip([spec.response_column, spec.correlation_column], LABELS)))
    f["fold"], f["target"] = name, spec.name
    return f


def locked_fits(target):
    def fetch(name):
        return {r["fold"]: r for r in json.loads((RUNG / name).read_bytes()) if r["target"] == target}
    return fetch("fits.json"), fetch("ensemble_diagnostics.json")


def fit_target(panel, spec):
    """Hold all rung-3 hyperparameters and fold-specific validation weights fixed across variants."""
    target = spec.name
    fits, mixes = locked_fits(target)
    mats = matrices(panel, spec)
    ref = pd.read_parquet(RUNG/"predictions.parquet", filters=[("target", "=", target)])
    records, chunks = [], []
    for fold in CONF["folds"]:
        name = fold["name"]
        if name < "fold_03":
            continue
        tr, va, te = partitions(panel, spec, fold)
        joined = tr.append(va)
        output = frame(panel, spec, te, name)
        cfg = fits[name]
        weight = mixes[name]["selected_weight"]["xgboost_weight"]
        if cfg["final_fit_rows"] != len(joined) or cfg["outer_test_rows"] != len(te):
            raise ValueError("Original v2 split mismatch")
        for b, (matrix, cols, simple) in mats.items():
            core.validate_feature_columns(cols)
            xy, test = matrix.loc[joined], matrix.loc[te]
            tree = rung.xgb_model(cfg["selected_candidate"]["config"], n_estimators=cfg["final_n_estimators"],
                                   early_stopping_rounds=None, device="cuda" if cfg["cuda_confirmed"] else "cpu")
            tree.fit(xy[cols], xy[spec.response_column], verbose=False)
            xgb = tree.predict(test[cols])
            enet, _ = core.fit_predict_linear("elastic_net", xy, test, cols, spec.response_column,
                                              cfg["elastic_net_parameters_for_ensemble"])
            output[b+"_tree"] = xgb
            output[b+"_enet"] = enet
            output[b+"_mix"] = weight*xgb + (1-weight)*enet
            penalty, _ = core.select_linear_hyperparameters(
                "lasso", matrix.loc[tr], matrix.loc[va], simple, spec.response_column,
                alpha_grid=CONF["linear_alpha_grid"])
            output[b+"_lasso"], _ = core.fit_predict_linear(
                "lasso", xy, test, simple, spec.response_column, penalty)
            if b == "orig":
                for model, col in [("xgboost", "orig_tree"), ("elastic_xgboost_ensemble", "orig_mix")]:
                    old = ref[ref.fold.eq(name) & ref.model.eq(model)]
                    if old.empty and col == "orig_mix" and target != "t2_etf":
                        continue
                    old = old.set_index(INDEX).sort_index()
                    now = output.set_index(INDEX).sort_index()
                    pd.testing.assert_frame_equal(now[LABELS], old[LABELS])
                    np.testing.assert_allclose(now[col], old.predicted_fisher_z, rtol=1e-7, atol=1e-7)
            records.append(dict(target=target, fold=name, block=b, train=len(tr), validation=len(va),
                                test=len(te), first_test=output.forecast_date.min(),
                                last_fit_label=panel.loc[joined, spec.target_end_column or "forecast_date"].max(),
                                alpha=penalty["alpha"], tree_weight=weight, trees=cfg["final_n_estimators"],
                                features=len(cols)))
        chunks.append(output)
        print(target, name, len(te), flush=True)
    pred = pd.concat(chunks, ignore_index=True)
    if pred.duplicated(INDEX).any() or pred.isna().any().any():
        raise ValueError("Missing or duplicate predictions")
    common.atomic_parquet(OUT/"transfer"/f"{target}.parquet", pred)
    csv(ROOT/"transfer"/f"{target}_fits.csv", records)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--targets", choices=TARGETS, nargs="+", default=TARGETS)
    selected = args.parse_args().targets
    panel = load()
    for t in selected:
        fit_target(panel, next(s for s in core.target_specs() if s.name == t))
    sources = [PROTOCOL, PATHS.panel, hist.OUTPUT, RUNG/"fits.json",
               RUNG/"predictions.parquet", RUNG/"ensemble_diagnostics.json"]
    common.atomic_json(ROOT/"transfer/inputs.json", {str(p.as_posix()): common.sha256_file(p) for p in sources})


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
