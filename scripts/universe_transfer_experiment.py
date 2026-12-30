"""Experiment 10. Freeze dated ETF cohorts and test the original models on later dates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import sector_risk_experiment as reports
from scripts import session_hedge_data as hedge
from scripts import universe_transfer_backtest as backtest
from scripts import universe_transfer_features as features
from scripts import universe_transfer_models as models


PROTOCOL = Path("config/spread_return_v10.json")
PRIOR = Path("experiments/spread_return/v9/manifest.json")
ROOT = Path("data/experiment10")
OUT = Path("outputs/spread_return/v10")
RESULTS = Path("experiments/spread_return/v10")


def load_spec():
    data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    spec = json.loads(PROTOCOL.read_bytes())
    data._verify(PRIOR, spec["prior_manifest_sha256"])
    for name, digest in json.loads(PRIOR.read_bytes())["sha256"].items():
        if name.endswith(".py"):
            data._verify(Path(name), digest)
    return spec


def validate_membership(frame, prior, spec):
    """Accept one contemporaneously disclosed cohort covering all planned entries."""
    test = spec["evaluation"]
    n = spec["studies"]["expanded"]
    if (frame.isna().any().any() or frame.stock.duplicated().any()
            or not (frame.as_of.lt(frame.filed) & frame.filed.lt(frame.effective_from)
                    & frame.effective_from.le(test["start"])
                    & frame.effective_until_exclusive.gt(test["end"])).all()):
        raise ValueError("Incomplete, overlapping, late or expired membership")
    old = {s for group in prior["sectors"] for s in group["stocks"]}
    membership = frame.assign(new_stock=~frame.stock.isin(old), new_only=False)
    sectors = []
    for group in prior["sectors"]:
        sector = membership[membership.sector.eq(group["name"])].sort_values("reported_rank")
        if (list(sector.reported_rank) != list(range(1, n+1))
                or not sector.weight_pct.is_monotonic_decreasing or sector.weight_pct.min() <= 0
                or not sector.benchmark.eq(group["benchmark"]).all()
                or sector.accession.nunique() != 1):
            raise ValueError("Invalid sector, rank or disclosure weight")
        k = spec["studies"]["new_only"]
        new = sector[sector.new_stock].head(k)
        if len(new) < k:
            raise ValueError("Too few new names for the balanced transfer check")
        membership.loc[new.index, "new_only"] = True
        sectors.append({**group, "stocks": sector.stock.tolist()})
    if len(membership) != n * len(sectors):
        raise ValueError("Extra membership rows")
    return membership, {**prior, "description": "July 2026 SEC-disclosed cohort", "sectors": sectors}


def prepare(spec):
    frozen = spec["universe"]
    source = Path(frozen["membership"])
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != frozen["membership_sha256_lf"]:
        raise ValueError("Membership changed")
    original = Path(frozen["prior"])
    data._verify(original, frozen["prior_sha256"])
    members, universe = validate_membership(pd.read_csv(source), json.loads(original.read_bytes()), spec)
    ROOT.mkdir(parents=True, exist_ok=True)
    reports.write_json(ROOT / "universe.json", universe)
    return members


def collect(spec):
    """Build the inputs without fitting or measuring holdout performance."""
    test = spec["evaluation"]
    raw, prices, sessions, audit = features.build(ROOT, start=test["start"], end=test["end"])
    if audit["entry_dates"] != test["entries"] or audit["stocks"] != 50:
        raise ValueError("Holdout coverage differs from the design")
    OUT.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(OUT / "features.parquet", index=False)
    prices.to_parquet(OUT / "prices.parquet", index=False)
    pd.DataFrame({"session": sessions}).to_parquet(OUT / "sessions.parquet", index=False)
    audit["cache_sha256"] = {k: data.sha256_file(OUT / k) for k in
                            ["features.parquet", "prices.parquet", "sessions.parquet"]}
    audit["feature_builder_sha256"] = data.sha256_file(Path(features.__file__))
    reports.write_json(OUT / "inputs.json", audit)
    print("Forecast rows", len(raw), "Missing inputs by column", audit["missing_by_column"], flush=True)


def inputs():
    audit = json.loads((OUT / "inputs.json").read_bytes())
    data._verify(Path(features.__file__), audit["feature_builder_sha256"])
    for filename, digest in audit["input_sha256"].items():
        data._verify(Path(filename), digest)
    for filename, digest in audit["cache_sha256"].items():
        data._verify(OUT / filename, digest)
    return (pd.read_parquet(OUT / "features.parquet"), pd.read_parquet(OUT / "prices.parquet"),
            pd.DatetimeIndex(pd.read_parquet(OUT / "sessions.parquet").session, name=None), audit)


def decisions(overview, tests):
    selected = tests[tests.study.eq("expanded") & tests.block_sessions.eq(10)]
    support = {}
    for m in "AB":
        schedule = m + "_sectors"
        net = overview.loc[overview.study.eq("expanded") & overview.schedule.eq(schedule)
                           & overview.variant.eq(m), "total_net"].item()
        comparisons = selected[selected.schedule.eq(schedule) & selected.candidate.eq(m)
                               & selected.base.isin(["random", "momentum", "reversal"])]
        if len(comparisons) != 3 or not comparisons.base.is_unique or comparisons.ci_low.isna().any():
            raise ValueError("Expected one primary comparison per benchmark")
        support[m] = bool(net > 0 and comparisons.ci_low.gt(0).all())
    return support


def evaluation_dates(raw, sessions, test):
    window = sessions[(sessions >= test["start"]) & (sessions <= test["end"])]
    dates = pd.DatetimeIndex(sorted(raw.forecast_date.unique()))
    if (len(window) != test["sessions"] or not dates.equals(window[:-4])
            or not np.array_equal(sessions.take(sessions.get_indexer(raw.forecast_date)-1), raw.asof_session)):
        raise ValueError("Evaluation dates or information cutoff differ from protocol")
    return pd.DataFrame({"trade_date": window, "fold": test["fold"]})


def filter_entries(raw):
    """Withdraw a whole new allocation if the required history is incomplete before entry."""
    required = list(models.T2.core_features) + ["rolling_beta", "persistence_correlation"]
    missing = ~np.isfinite(raw[required].to_numpy(float)).all(axis=1)
    skipped = sorted(raw.loc[missing, "forecast_date"].unique())
    if len(skipped) == raw.forecast_date.nunique():
        raise ValueError("No complete signals")
    return raw[~raw.forecast_date.isin(skipped)].copy(), [str(pd.Timestamp(d).date()) for d in skipped]


def annotate(tables, days, cfg):
    """Report the actual fixed-capital period, alongside the v9 annualized convention."""
    scale = days / cfg["portfolio"]["annualization"]
    for frame in ("random", "persistence"):
        t = tables[frame]
        for col in ("mean_net", "p025_net", "p975_net"):
            t["period_" + col] = scale * t[col]
    for col in ("estimate", "ci_low", "ci_high"):
        tables["comparisons"]["period_" + col] = scale * tables["comparisons"][col]
    attrib = tables["sectors"]
    attrib["period_net"] = scale * attrib.net_return
    excluded = attrib[~attrib.sector.isin(["Health Care", "Semiconductors"])]
    other = excluded.groupby(["study", "schedule", "variant"]).period_net.sum()
    tables["overview"] = tables["overview"].join(
        other.rename("period_ex_health_semis"), on=["study", "schedule", "variant"], validate="one_to_one")


def attribution(folder, members):
    """Summarize time concentration and use of new names without publishing raw prices."""
    new = members.loc[members.new_stock, "stock"]
    monthly, selection = [], []
    for key in ("A_sectors", "B_sectors", "all"):
        daily = pd.read_parquet(folder / f"{key}_daily.parquet")
        grouped = daily.assign(month=daily.trade_date.dt.strftime("%Y-%m")).groupby(["variant", "month"])
        results = grouped.agg(days=("trade_date", "size"), net=("net_return", "sum"),
                              gross=("gross_return", "sum"), exposure=("gross_exposure", "mean"))
        monthly.append(results.reset_index().assign(schedule=key))
        orders = pd.read_parquet(folder / f"{key}_orders.parquet")
        for variant, trades in orders.groupby("variant"):
            first, second = trades.long.isin(new), trades.short.isin(new)
            selection.append({"schedule": key, "variant": variant, "entries": len(trades),
                              "new_long": first.mean(), "new_short": second.mean(),
                              "either_new": (first | second).mean(), "both_new": (first & second).mean(),
                              "distinct_stocks": len(set(trades.long) | set(trades.short))})
    return pd.concat(monthly, ignore_index=True), pd.DataFrame(selection)


def run(spec, members):
    cfg = models._locked(2)
    test = spec["evaluation"]
    raw, prices, sessions, audit = inputs()
    calendar = evaluation_dates(raw, sessions, test)
    raw, skipped = filter_entries(raw)
    corr, corr_fit = models.fit_correlation()
    model, calibration, model_fit = models.fit_spread()
    raw["predicted_correlation"] = models.predict_correlation(corr, raw)
    panel, paths = hedge.build(raw.assign(fold=test["fold"]), prices, sessions, "fixed")
    held = panel[["fold", "forecast_date", "stock", "benchmark"]]
    if held.duplicated().any() or not panel.end_date.le(test["end"]).all():
        raise ValueError("Duplicate entries or overlapping borders")
    # Only pre-open columns and the scheduled exit date can enter stock selection.
    predictions = models.predict_spread(model, panel.drop(columns=["day_target", "night_target", "actual_return"]))
    predictions.to_parquet(OUT / "scores.parquet", index=False)
    panel.to_parquet(OUT / "fixed_panel.parquet", index=False)
    tables, checks = {}, {}
    for study, n in spec["studies"].items():
        eligible = members.loc[members.new_only, "stock"] if study == "new_only" else members.stock
        selected = panel[panel.stock.isin(eligible)]
        schedule = paths[paths.stock.isin(eligible)]
        scores = predictions[predictions.stock.isin(eligible)]
        if set(selected.stock) != set(eligible) or selected.stock.nunique() != 5*n:
            raise ValueError("Missing or unexpected membership")
        pairs = models.candidates(scores, calibration, .02, cfg)
        folder = OUT / study
        folder.mkdir(parents=True, exist_ok=True)
        pairs.to_parquet(folder / "candidates.parquet", index=False)
        checks[study], frames = backtest.run(
            selected, schedule, prices, sessions, calendar, cfg, pairs, spec["random"], folder,
            names=n, skipped=skipped)
        frames["monthly"], frames["selection"] = attribution(folder, members)
        for k, v in frames.items():
            tables.setdefault(k, []).append(v.assign(study=study))
    tables = {k: pd.concat(values, ignore_index=True) for k, values in tables.items()}
    annotate(tables, len(calendar), cfg)
    tables.update(membership=members, calibration=calibration)
    report = {"evaluation": test, "skipped_entry_dates": skipped, "checks": checks,
              "supported": decisions(tables["overview"], tables["comparisons"]),
              "inputs": audit, "fit": {"correlation": corr_fit, "spread": model_fit}}
    reports.save_tables(tables, RESULTS, OUT, PROTOCOL, Path("scripts").glob("universe_transfer_*.py"), report)
    print("Decision", report["supported"], flush=True)
    print(tables["overview"].pivot(index=["study", "schedule"], columns="variant", values="total_net"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "inputs", "evaluate", "all"], default="all")
    stage = parser.parse_args().stage
    spec = load_spec()
    members = prepare(spec)
    if stage in ("all", "inputs"):
        collect(spec)
    if stage in ("all", "evaluate"):
        run(spec, members)
