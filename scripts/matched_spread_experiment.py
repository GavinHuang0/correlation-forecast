"""Compare day, gap and pooled scores with equal initial gross in each sector."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

from scripts import continuous_spread_data as data
from scripts import continuous_spread_experiment as accounting
from scripts import matched_spread_metrics as metrics
from scripts import matched_spread_rank as models
from scripts import session_hedge_execution as execution
from scripts import session_hedge_experiment as v3
from scripts.build_bollerslev_core_features import sha256_file
from scripts.continuous_spread_rank import GROUP, choose_pairs
from scripts.spread_return_experiment import write_json


PROTOCOL = Path("config/spread_return_v4.json")
RESULTS = Path("experiments/spread_return/v4")
OUT = Path("outputs/spread_return/v4")
ARM = ["model", "variant"]


def load_inputs():
    data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    protocol = json.loads(PROTOCOL.read_bytes())
    source = protocol["source"]
    manifest = Path(source["manifest"])
    data._verify(manifest, source["manifest_sha256"])
    prior = json.loads(manifest.read_bytes())
    data._verify(v3.PROTOCOL, prior["protocol_sha256"])
    cfg, _, _, prices, sessions = v3.load_inputs()
    for filename, digest in prior["sha256"].items():
        if filename.endswith(".py"):
            data._verify(Path(filename), digest)

    def read(*parts):
        path = v3.OUT.joinpath(*parts)
        data._verify(path, prior["sha256"][path.as_posix()])
        return pd.read_parquet(path)

    panel, paths = read("fixed_panel.parquet"), read("fixed_paths.parquet")
    archives = {name: {key: read(name, key + ".parquet")
                       for key in ("split_predictions", "daily_returns", "picks")}
                for name in cfg["studies"]}
    return protocol, cfg, panel, paths, prices, sessions, archives


def check_entries(selected, positions, budget):
    """Check actual aggregate entries against the budget before cohort netting."""
    if selected.empty or positions.empty:
        raise ValueError("Expected a nonempty portfolio")
    gross = (2 + selected.hedge.abs()) * selected.entry_weight
    np.testing.assert_allclose(gross, budget, rtol=0., atol=1e-14)
    if selected.duplicated(GROUP).any():
        raise ValueError("Duplicate allocation")
    # The first open of each fold has no prior shares or overlapping cohorts.
    first = selected.groupby("fold").forecast_date.min()
    initial = positions[positions.trade_date.eq(positions.fold.map(first))]
    observed = initial.groupby("fold").trade_open.apply(lambda x: x.abs().sum())
    expected = gross[selected.forecast_date.eq(selected.fold.map(first))].groupby(selected.fold).sum()
    pd.testing.assert_series_equal(observed, expected, check_names=False, check_exact=False,
                                   rtol=0., atol=1e-12)
    return float((gross - budget).abs().max())


def check_recent(pairs, prior, calibration):
    """When v3 assigned positive weight, the latest-only ranking must be identical."""
    keys = [*GROUP, "model"]
    fallback = calibration.set_index(["fold", "model"]).recent_fallback
    recent = pairs[pairs.variant.eq("recent")].join(fallback, on=["fold", "model"])
    if recent.recent_fallback.isna().any():
        raise ValueError("Missing calibration diagnostics")
    saved = pd.concat([choose_pairs(part).assign(model=m) for m, part in prior.groupby("model")])
    actual = recent[~recent.recent_fallback].set_index(keys)[["long", "short"]].sort_index()
    expected = saved.join(fallback, on=["fold", "model"])
    expected = expected[~expected.recent_fallback].set_index(keys)[["long", "short"]].sort_index()
    pd.testing.assert_frame_equal(actual, expected)
    return len(actual)


def simulate(pairs, panel, calendar, paths, prices, sessions, archive, cfg, settings, folder):
    names = pd.concat([
        panel[[col, "sector"]].rename(columns={col: "symbol"}) for col in ("stock", "benchmark")
    ]).drop_duplicates().set_index("symbol").sector
    if not names.index.is_unique:
        raise ValueError("Each symbol needs one sector for additive attribution")
    costs = cfg["screen"]
    new = pairs[pairs.accepted]
    saved = archive["picks"]
    screened = saved[saved.book.eq("split")].assign(variant="screened")
    blocks, contributions, errors = [], [], []
    allocations = pd.concat([new, screened], ignore_index=True)
    paths = paths[paths.fold.isin(calendar.fold.unique())]
    for (model, variant), trades in allocations.groupby(ARM):
        daily, pos = execution.execute(trades, paths, prices, sessions, calendar)
        if variant != "screened":
            errors.append(check_entries(trades, pos, settings["gross_per_sector"]))
        v3.reconcile_targets(trades, panel, daily)
        blocks.append(daily.assign(model=model, variant=variant))
        sector = v3.sector_contributions(pos, names, calendar, cfg)
        sector["net_excluding_sector"] = sector.net_return.sum() - sector.net_return
        contributions.append(sector.assign(model=model, variant=variant))
        pos.to_parquet(folder / f"{model}_{variant}_positions.parquet", index=False)
    daily = accounting.charge_costs(pd.concat(blocks, ignore_index=True),
                                    costs["cost_bps_per_side"], costs["borrow_rate"])
    difference = v3.check_archive(daily[daily.variant.eq("screened")],
                                  archive["daily_returns"], "split_fixed")
    checks = {"max_entry_gross_error": max(errors), "max_v3_daily_error": difference}
    return daily, pd.concat(contributions, ignore_index=True), checks


def rank_table(pairs, accuracy):
    keys = GROUP + ARM
    observed = pairs.merge(accuracy, on=keys, validate="one_to_one", how="outer")
    if observed.isna().any().any():
        raise ValueError("Unmatched rank evaluation")
    both = pd.concat([observed, observed.assign(fold="pooled")], ignore_index=True)
    return both.groupby([*ARM, "fold"], as_index=False).agg(
        sector_dates=("gap", "size"), traded=("accepted", "sum"),
        entry_dates=("forecast_date", "nunique"), pair_accuracy=("pair_accuracy", "mean"),
        rank_ic=("rank_ic", "mean"), day_ic=("day_ic", "mean"), night_ic=("night_ic", "mean"),
        gross_pair_edge=("realized_edge", "mean"),
    )


def study_results(name, protocol, cfg, panel, paths, prices, sessions, archive):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    study = cfg["studies"][name]
    calendar = data.study_calendar(cfg, study, sessions)
    scores, calibration = models.walk_forward(panel, study, cfg, protocol["calibration"])
    raw_error = models.verify_forecasts(scores, archive["split_predictions"])
    settings = protocol["portfolio"]
    pairs, forecasts = models.select(scores, settings)
    matched = check_recent(pairs, archive["split_predictions"], calibration)
    scores.to_parquet(folder / "component_scores.parquet", index=False)
    pairs.to_parquet(folder / "pairs.parquet", index=False)
    accuracy = models.evaluate(forecasts, panel)
    ranking = rank_table(pairs, accuracy)
    daily, sectors, checks = simulate(pairs, panel, calendar, paths, prices, sessions, archive,
                                      cfg, settings, folder)
    checks["max_v3_raw_score_error"] = raw_error
    checks["v3_unscreened_pair_matches_outside_fallback"] = matched
    daily.to_parquet(folder / "daily_returns.parquet", index=False)
    portfolio, contrasts = metrics.summarize(daily, cfg)
    portfolio["net_per_mean_gross"] = portfolio.annualized_net / portfolio.mean_gross_exposure.where(
        portfolio.mean_gross_exposure > 0
    )
    costs = cfg["screen"]
    base = (portfolio.cost_bps.eq(costs["cost_bps_per_side"])
            & portfolio.borrow_rate.eq(costs["borrow_rate"]) & portfolio.fold.eq("pooled"))
    pooled = portfolio[base].copy()
    early = daily[daily.trade_date.lt("2026-01-01")]
    prior = early.groupby(ARM).net_return.mean() * cfg["portfolio"]["annualization"]
    pooled = pooled.join(prior.rename("net_through_2025"), on=ARM, validate="one_to_one")
    attributed = sectors.groupby(ARM).net_return.sum()
    pd.testing.assert_series_equal(attributed, pooled.set_index(ARM).annualized_net.sort_index(),
                                   check_names=False, check_exact=False, rtol=0., atol=1e-12)
    weight_cols = ["recent_weight", "combined_weight"]
    changes = calibration.groupby("model")[weight_cols].diff().abs()
    stability = changes.groupby(calibration.model).mean().reset_index()
    decision = {}
    main = contrasts[contrasts.block_sessions.eq(cfg["inference"]["block_sessions"][0])]
    for model in "AB":
        comparisons = main[main.candidate.eq(f"{model}_combined")
                           & main.base.isin([f"{model}_day", f"{model}_night"])]
        decision[model] = bool(len(comparisons) == 2 and comparisons.ci_low.gt(0).all()
                               and (2 * comparisons.folds_improved > comparisons.folds_total).all())
    print(name, pooled[["model", "variant", "mean_gross_exposure", "annualized_net",
                        "net_through_2025"]].round(5).to_string(index=False), sep="\n", flush=True)
    summary = {"checks": checks, "beats_both": decision,
               "mean_absolute_weight_change": accounting.records(stability),
               "pooled": accounting.records(pooled)}
    return summary, {"portfolio": portfolio, "comparisons": contrasts, "ranking": ranking,
                     "calibration": calibration, "sectors": sectors, "overview": pooled}


def main():
    protocol, cfg, panel, paths, prices, sessions, archives = load_inputs()
    RESULTS.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(PROTOCOL)
    summary = {"protocol_sha256": digest, "studies": {}}
    tables = {}
    for name, archive in archives.items():
        report, frames = study_results(name, protocol, cfg, panel, paths, prices, sessions, archive)
        summary["studies"][name] = report
        for key, frame in frames.items():
            tables.setdefault(key, []).append(frame.assign(study=name))
    write_json(RESULTS / "summary.json", summary)
    for key, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(
            RESULTS / f"{key}.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
    files = [*Path("scripts").glob("matched_spread_*.py"), *OUT.rglob("*.parquet"),
             *RESULTS.glob("*.csv"), RESULTS / "summary.json"]
    write_json(RESULTS / "manifest.json", {
        "protocol_sha256": digest,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
        "sha256": {path.as_posix(): sha256_file(path) for path in sorted(files)},
    })


if __name__ == "__main__":
    main()
