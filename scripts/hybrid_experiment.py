"""Run the wider historical diagnostic or the disjoint Experiment 12 test."""

import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import hybrid_comparison as compare
from scripts import hybrid_inputs as inputs
from scripts import hybrid_signal
from scripts import sector_benchmark_experiment as v11
from scripts import universe_transfer_experiment as v10
from scripts.build_bollerslev_core_features import sha256_file
from scripts.spread_return_experiment import write_json


def fit(test_end):
    """The sole modification to the historic fits is the permitted scoring end date."""
    manifest = json.loads(v11.inputs.MANIFEST.read_bytes())
    prior = v10.RESULTS / "summary.json"
    inputs.data._verify(prior, manifest["sha256"][prior.as_posix()])
    saved = json.loads(prior.read_bytes())["fit"]
    corr, tree = v10.models.fit_correlation()
    model, calibration, spread = v10.models.fit_spread()
    for current, expected in ((tree, saved["correlation"]), (spread, saved["spread"])):
        if json.loads(json.dumps(current)) != expected:
            raise ValueError("Fit differs from frozen v10 diagnostics")
    if tree["validation_last_label"] > "2026-06-30" or calibration.valid_end.gt("2026-06-30").any():
        raise ValueError("Training boundary violated")
    fold = {**model.fold, "test_end": test_end}
    return replace(model, fold=fold), replace(corr, fold=fold), calibration


def window(raw, sessions, design):
    """Reserve the final four sessions for exits, with no positions across samples."""
    dates = sessions[(sessions >= design["warmup"]) & (sessions <= design["end"])]
    eligible = dates[:-4]
    scored = dates[dates >= design["start"]]
    if (len(scored) != design["sessions"] or len(scored) - 4 != design["entries"]
            or scored[0] != pd.Timestamp(design["start"]) or dates[-1] != pd.Timestamp(design["end"])
            or len(dates) - len(scored) < 20 or dates[0] != pd.Timestamp(design["warmup"])):
        raise ValueError("Incomplete evaluation or warmup sessions")
    rows = raw[raw.forecast_date.isin(eligible)].copy()
    if (not pd.DatetimeIndex(sorted(rows.forecast_date.unique())).equals(eligible)
            or rows.duplicated(["forecast_date", "stock"]).any()
            or not rows.groupby("forecast_date").size().eq(75).all()
            or not np.array_equal(sessions.take(sessions.get_indexer(rows.forecast_date)-1),
                                  rows.asof_session)):
        raise ValueError("Incomplete forecast grid or incorrect information date")
    rows, missing = v10.filter_entries(rows)
    if missing:
        raise ValueError(f"Missing required data. Stop for coverage review on {missing}")
    return rows, pd.DataFrame({"trade_date": dates, "fold": v10.models.FOLD["name"]})


def cache_inputs(spec, which, members, root, archive):
    study = spec[which]
    if which == "replay":
        raw, prices, sessions, audit = inputs.replay_inputs(members, study["warmup"])
    else:
        inputs.verify_official(root, study["end"])
        raw, prices, sessions, audit = v10.features.build(root, start=study["warmup"], end=study["end"])
        if [d.strftime("%Y-%m-%d") for d in sessions if d >= pd.Timestamp(study["warmup"])] != inputs.calendar_check(spec):
            raise ValueError("Forward trading sessions changed")
    window(raw, sessions, study)
    tables = {"features": raw, "prices": prices, "sessions": pd.DataFrame({"trade_date": sessions})}
    digests = {}
    for name, frame in tables.items():
        path = archive / (name + ".parquet")
        frame.to_parquet(path, index=False)
        digests[path.name] = sha256_file(path)
    audit.update(protocol_sha256=sha256_file(inputs.PROTOCOL), cache_sha256=digests,
                 builder=sha256_file(Path(inputs.__file__)))
    write_json(archive / "inputs.json", audit)


def load_inputs(archive):
    audit = json.loads((archive / "inputs.json").read_bytes())
    inputs.data._verify(inputs.PROTOCOL, audit["protocol_sha256"])
    inputs.data._verify(Path(inputs.__file__), audit["builder"])
    for path, digest in audit["cache_sha256"].items():
        inputs.data._verify(archive / path, digest)
    for path, digest in audit["input_sha256"].items():
        inputs.data._verify(Path(path), digest)
    return (pd.read_parquet(archive / "features.parquet"), pd.read_parquet(archive / "prices.parquet"),
            pd.DatetimeIndex(pd.read_parquet(archive / "sessions.parquet").trade_date, name=None), audit)


def reference(cfg, archive):
    """Reproduce every original 50-name daily book, hybrid included."""
    if not (v11.inputs.SOURCE / "audit.json").is_file():
        v11.inputs.prepare_v10()
    panel, paths, prices, sessions, full, studies, _ = v11.inputs.load_v10()
    pairs, _ = studies["expanded"]
    folder = archive / "original50"
    checks, tables = compare.run(panel, paths, prices, sessions, full, pairs, "2026-08-03", folder, cfg, 10)
    for schedule, stock in compare.ARMS.values():
        name = schedule + "_daily.parquet"
        current = pd.read_parquet(folder / name)
        prior = pd.read_parquet(v10.OUT / "expanded" / name)
        v11.check_daily(current[current.variant.eq(stock)], prior[prior.variant.eq(stock)])
    return checks, tables


def composition(folder, members):
    rows = []
    additional = set(members[members.added].stock)
    for model, (schedule, stock) in compare.ARMS.items():
        orders = pd.read_parquet(folder / (schedule + "_orders.parquet"))
        chosen = orders[orders.variant.eq(stock)]
        a, b = chosen.long.isin(additional), chosen.short.isin(additional)
        rows.append({"model": model, "entries": len(chosen), "either_added": (a | b).sum(),
                     "both_added": (a & b).sum(), "distinct_stocks": len(set(chosen.long) | set(chosen.short))})
    return pd.DataFrame(rows)


def by_month(folder):
    daily = pd.read_parquet(folder / "daily.parquet")
    actual = daily[daily.variant.eq("model")].copy()
    actual["month"] = actual.trade_date.dt.strftime("%Y-%m")
    return actual.groupby(["model", "month"], as_index=False).agg(
        days=("trade_date", "size"), net=("net_return", "sum"), gross=("gross_return", "sum"),
        exposure=("gross_exposure", "mean"), costs=("trading_cost", "sum"), borrow=("borrow_cost", "sum"))


def evaluate(spec, cfg, which, members, archive):
    study = spec[which]
    if not inputs.available(study):
        raise ValueError("Cannot evaluate an unfinished period")
    raw, prices, sessions, audit = load_inputs(archive)
    usable, calendar = window(raw, sessions, study)
    model, corr, calibration = fit(spec["signal"]["exit"] if which == "replay" else study["end"])
    usable["predicted_correlation"] = v10.models.predict_correlation(corr, usable)
    panel, paths = v10.hedge.build(usable.assign(fold=model.fold["name"]), prices, sessions, "fixed")
    if panel.end_date.gt(study["end"]).any():
        raise ValueError("Holding crossed the evaluation boundary")
    scores = v10.models.predict_spread(model, panel.drop(columns=["actual_return", "day_target", "night_target"]))
    scores.to_parquet(archive / "scores.parquet", index=False)
    checks, studies, tables = {}, {}, {"calibration": calibration, "membership": members}
    if which == "replay":
        selections, checks["signal"] = hybrid_signal.run(
            raw, prices, sessions, model, corr, calibration, cfg, spec["signal"]["exit"], panel)
        selections.to_parquet(archive / "signal.parquet", index=False)
        checks["original50"], studies["original50"] = reference(cfg, archive)
    groups = {"expanded75": members.stock}
    if which == "replay":
        groups["new20"] = members[members.new_only].stock
    # The last replay session and the diagnostic entry use disjoint accounting.
    marks = prices[prices.trade_date.le(study["end"])]
    history = sessions[sessions <= study["end"]]
    changes = []
    for name, stocks in groups.items():
        folder = archive / name
        folder.mkdir(exist_ok=True)
        pairs = v10.models.candidates(scores[scores.stock.isin(stocks)], calibration, .02, cfg)
        pairs.to_parquet(folder / "candidates.parquet", index=False)
        checks[name], studies[name] = compare.run(
            panel[panel.stock.isin(stocks)], paths[paths.stock.isin(stocks)], marks, history,
            calendar, pairs, study["start"], folder, cfg, names=len(stocks)//5)
        changes.append(composition(folder, members).assign(study=name))
    tables["selection"] = pd.concat(changes, ignore_index=True)
    tables["monthly"] = pd.concat([by_month(archive / name).assign(study=name) for name in studies],
                                  ignore_index=True)
    for key in studies["expanded75"]:
        tables[key] = pd.concat([frames[key].assign(study=name) for name, frames in studies.items()],
                                ignore_index=True)
    result = {"sample": which, "evaluation": study, "checks": checks,
              "confirmatory": which == "forward", "frozen_v10_fit_reproduced": True,
              "promotion": (checks["expanded75"]["supported"]["H"]
                            and checks["expanded75"]["hybrid_superior"]) if which == "forward" else None,
              "inputs": audit}
    folder = inputs.RESULTS / which
    scripts = [*Path("scripts").glob("hybrid_*.py"), archive / "inputs.json", inputs.PROTOCOL,
               Path(study["roster"])]
    v11.v6.save_tables(tables, folder, archive, inputs.PROTOCOL, scripts, result)
    print(which, "net period returns", flush=True)
    print(tables["overview"].pivot(index="study", columns="model", values="total_net"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=["forward", "replay"], default="forward")
    parser.add_argument("--stage", choices=["fetch", "inputs", "evaluate", "run"], default="run")
    args = parser.parse_args()
    spec, cfg = inputs.design()
    which, stage = args.sample, args.stage
    study = spec[which]
    members, root = inputs.cohort(spec, which)
    if not inputs.available(study):
        today = datetime.now(inputs.NY).date()
        if inputs.SCHEDULE.exists():
            inputs.calendar_check(spec)
        print(f"Pending as of {today} New York. {len(members)} stocks, {study['start']} through "
              f"{study['end']}, {study['sessions']} sessions, {study['entries']} entries. No scores.")
        return
    if stage == "fetch":
        inputs.fetch(spec, which)
        return
    inputs.calendar_check(spec)
    archive = inputs.ARCHIVE / which
    archive.mkdir(exist_ok=True, parents=True)
    if stage in ("run", "inputs"):
        cache_inputs(spec, which, members, root, archive)
    if stage in ("run", "evaluate"):
        evaluate(spec, cfg, which, members, archive)


if __name__ == "__main__":
    main()
