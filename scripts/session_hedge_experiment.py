"""Reproduce v3 and check matched control books against the archived v2 cash flows."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

from scripts import build_bollerslev_core_features as core
from scripts import continuous_spread_data as v2_data
from scripts import continuous_spread_experiment as v2
from scripts import session_hedge_data as data
from scripts import session_hedge_execution as execution
from scripts import session_hedge_metrics as metrics
from scripts import session_hedge_rank as models
from scripts.spread_return_experiment import write_json


PROTOCOL = Path("config/spread_return_v3.json")
RESULTS = Path("experiments/spread_return/v3")
OUT = Path("outputs/spread_return/v3")
HEDGES = ("fixed", "daily", "session")
ENTRY = ["fold", "forecast_date", "sector", "benchmark"]


def load_inputs():
    v2_data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    protocol = json.loads(PROTOCOL.read_bytes())
    sources = protocol["source"]
    manifest = Path(sources["v2_manifest"])
    v2_data._verify(manifest, sources["v2_manifest_sha256"])
    source = json.loads(manifest.read_bytes())
    cfg = v2_data.load_config()
    v2_data._verify(Path(sources["v2_protocol"]), source["protocol_sha256"])
    for filename, digest in source["sha256"].items():
        path = Path(filename)
        if path.suffix in (".py", ".parquet"):
            v2_data._verify(path, digest)
    cfg["predictors"] = protocol["predictors"]
    root = Path(sources["source_root"])
    prices = pd.read_parquet(root / "daily_prices.parquet")
    panel = pd.read_parquet(root / "panel.parquet")
    quant = json.loads(Path(cfg["source"]["quant_config"]).read_bytes())
    calendar = Path(quant["artifact_paths"]["dcc_calendar"])
    v2_data._verify(calendar, source["prices"]["source"]["calendar"])
    sessions = core.load_official_sessions(calendar)
    return cfg, root, panel, prices, sessions


def saved_picks(orders, panel, variant):
    """Recover both stock tickets and pre-existing allocations, ignoring ETF trades."""
    names = panel[["stock", "sector", "benchmark"]].drop_duplicates()
    keys = [*ENTRY, "model"]
    legs = orders[orders.variant.eq(variant)].merge(
        names, left_on="symbol", right_on="stock", validate="many_to_one"
    )
    long = legs.loc[legs.weight.gt(0), keys + ["stock", "weight"]]
    short = legs.loc[legs.weight.lt(0), keys + ["stock", "weight"]]
    pairs = long.merge(short, on=keys, suffixes=("_long", "_short"), how="outer",
                       validate="one_to_one")
    if pairs.isna().any().any() or pairs.empty:
        raise ValueError("Incomplete archived trade")
    np.testing.assert_allclose(pairs.weight_long, -pairs.weight_short, atol=1e-14, rtol=0)
    return pairs.rename(columns={"stock_long": "long", "stock_short": "short",
                                 "weight_long": "entry_weight"}).drop(columns="weight_short")


def reconcile_targets(selected, panel, daily):
    """Check the independent label and net-share P&L implementations per fold and period."""
    cols = ["day_target", "night_target"]
    lookup = panel.set_index(["fold", "forecast_date", "stock"])[cols]
    totals = np.zeros((len(selected), 2))
    for sign, leg in [(1, "long"), (-1, "short")]:
        keys = pd.MultiIndex.from_frame(selected[["fold", "forecast_date", leg]])
        totals += sign * lookup.reindex(keys).to_numpy()
    if not np.isfinite(totals).all():
        raise ValueError("Missing target for selected stock")
    expected = pd.DataFrame(totals * selected.entry_weight.to_numpy()[:, None],
                            columns=["intraday_return", "overnight_return"])
    realized = daily.groupby("fold")[list(expected)].sum()
    implied = expected.groupby(selected.fold.to_numpy()).sum().reindex(realized.index, fill_value=0.)
    np.testing.assert_allclose(implied, realized, rtol=0, atol=1e-12)


def check_archive(daily, prior, variant):
    keys = ["model", "fold", "trade_date"]
    columns = ["intraday_return", "overnight_return", "gross_exposure", "turnover",
               "short_dollar_days", "net_return"]
    left = daily.set_index(keys).sort_index()[columns]
    right = prior[prior.variant.eq(variant)].set_index(keys).sort_index()[columns]
    pd.testing.assert_index_equal(left.index, right.index)
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)
    return float((left - right).abs().max().max())


def sector_contributions(positions, names, calendar, cfg):
    """Descriptive attribution of actual net positions, including ETF trades."""
    costs = cfg["screen"]
    pos = v2.charge_costs(positions, costs["cost_bps_per_side"], costs["borrow_rate"])
    mapped = pos.symbol.map(names)
    if mapped.isna().any():
        raise ValueError("Every traded stock and ETF must have a unique sector")
    fields = ["intraday_return", "overnight_return", "trading_cost", "borrow_cost", "net_return"]
    totals = pos[fields].groupby(mapped.rename("sector")).sum().reindex(
        sorted(names.unique()), fill_value=0.
    )
    return (totals * (cfg["portfolio"]["annualization"] / len(calendar))).reset_index()


def run_study(name, cfg, root, datasets, prices, sessions):
    study = cfg["studies"][name]
    calendar = v2_data.study_calendar(cfg, study, sessions)
    here = OUT / name
    here.mkdir(parents=True, exist_ok=True)
    prior = pd.read_parquet(root / name / "daily_returns.parquet")
    orders = pd.read_parquet(root / name / "orders.parquet")
    results, diagnostics, rankings, trades = [], [], [], []
    archived = {"base": "screened"}
    if name == "primary":
        archived.update({"all": "all", "replay": "replay"})
    books = {book: saved_picks(orders, datasets["fixed"][0], old) for book, old in archived.items()}
    for book, hedge in [("joint", "fixed"), ("split", "fixed"), ("refit_daily", "daily"),
                        ("refit_session", "session")]:
        pred, choices, fits = models.walk_forward(
            datasets[hedge][0], study, cfg, hedge, joint=book == "joint"
        )
        pred.to_parquet(here / f"{book}_predictions.parquet", index=False)
        diagnostics.extend(dict(fit, book=book) for fit in fits)
        rankings.append(choices.assign(book=book))
        books[book] = choices.loc[choices.accepted].copy()
    write_json(here / "fits.json", diagnostics)
    # Some fields (e.g. day and night IC) are specific to a component model.
    pair_rows = pd.concat(rankings, ignore_index=True)
    pair_rows.to_parquet(here / "candidates.parquet", index=False)
    scores = []
    for book, part in pair_rows.groupby("book"):
        frame = v2.rank_metrics(part)
        for key in ["day_ic", "night_ic", "joint_ic"]:
            frame[key] = [
                part.loc[part.model.eq(row.model) &
                         (part.fold.eq(row.fold) | (row.fold == "pooled")), key].mean()
                for row in frame.itertuples()
            ]
        scores.append(frame.assign(book=book))
    for book, pairs in books.items():
        trades.append(pairs[[*ENTRY, "model", "long", "short", "entry_weight"]].assign(book=book))
    pd.concat(trades, ignore_index=True).to_parquet(here / "picks.parquet", index=False)

    errors, contributions = {}, []
    universe = datasets["fixed"][0]
    names = pd.concat([
        universe[[col, "sector"]].rename(columns={col: "symbol"})
        for col in ("stock", "benchmark")
    ]).drop_duplicates().set_index("symbol").sector
    if not names.index.is_unique:
        raise ValueError("Cannot attribute a symbol shared across sectors")
    costs = cfg["screen"]
    for hedge in HEDGES:
        panel, paths = datasets[hedge]
        in_sample = paths.fold.isin(calendar.fold.unique())
        paths = paths.loc[in_sample]
        for book, pairs in books.items():
            if book == "joint" and hedge != "fixed":
                continue
            if book.startswith("refit_") and book != f"refit_{hedge}":
                continue
            variant = book if book.startswith("refit_") else f"{book}_{hedge}"
            by_model = []
            for model in "AB":
                selected = pairs[pairs.model.eq(model)]
                days, pos = execution.execute(selected, paths, prices, sessions, calendar)
                reconcile_targets(selected, panel, days)
                by_model.append(days.assign(model=model, variant=variant))
                attribution = sector_contributions(pos, names, calendar, cfg)
                contributions.append(attribution.assign(model=model, variant=variant))
                pos.to_parquet(here / f"{model}_{variant}_positions.parquet", index=False)
            net = v2.charge_costs(pd.concat(by_model, ignore_index=True),
                                  costs["cost_bps_per_side"], costs["borrow_rate"])
            if hedge == "fixed" and book in archived:
                errors[book] = check_archive(net, prior, archived[book])
            results.append(net)
    daily = pd.concat(results, ignore_index=True)
    daily.to_parquet(here / "daily_returns.parquet", index=False)
    stats, contrasts = metrics.summarize(daily, cfg)
    pooled = stats[stats.fold.eq("pooled") & stats.cost_bps.eq(costs["cost_bps_per_side"])
                   & stats.borrow_rate.eq(costs["borrow_rate"])]
    sectors = pd.concat(contributions, ignore_index=True)
    by_arm = ["model", "variant"]
    attributed = sectors.groupby(by_arm).net_return.sum()
    expected = pooled.set_index(by_arm).annualized_net.sort_index()
    pd.testing.assert_index_equal(attributed.index, expected.index)
    np.testing.assert_allclose(attributed, expected, rtol=0, atol=1e-12)
    matched = contrasts[contrasts.block_sessions.eq(cfg["inference"]["block_sessions"][0])]
    print(name, pooled[["model", "variant", "active_days", "annualized_intraday",
                         "annualized_overnight", "annualized_turnover", "annualized_net",
                         "annualized_volatility", "net_sharpe"]].to_string(index=False),
          sep="\n", flush=True)
    summary = {"v2_max_daily_discrepancy": errors, "portfolio": v2.records(pooled),
               "comparisons": v2.records(matched)}
    return summary, stats, contrasts, pd.concat(scores, ignore_index=True), sectors


def main():
    cfg, root, panel, prices, sessions = load_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for hedge in HEDGES:
        enriched, paths = data.build(panel, prices, sessions, hedge)
        if hedge == "fixed":
            np.testing.assert_allclose(enriched.actual_return, panel.actual_return, atol=1e-12, rtol=0)
        enriched.to_parquet(OUT / f"{hedge}_panel.parquet", index=False)
        paths.to_parquet(OUT / f"{hedge}_paths.parquet", index=False)
        datasets[hedge] = enriched, paths
    digest = core.sha256_file(PROTOCOL)
    summary = {"protocol_sha256": digest, "studies": {}}
    tables = {"portfolio": [], "comparisons": [], "ranking": [], "sector_attribution": []}
    for name in cfg["studies"]:
        report, *frames = run_study(name, cfg, root, datasets, prices, sessions)
        summary["studies"][name] = report
        for dest, frame in zip(tables.values(), frames, strict=True):
            dest.append(frame.assign(study=name))
    write_json(RESULTS / "summary.json", summary)
    for label, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(
            RESULTS / f"{label}.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
    files = [*Path("scripts").glob("session_hedge_*.py"), *OUT.rglob("*.parquet"),
             *OUT.glob("*/fits.json"), *RESULTS.glob("*.csv"), RESULTS/"summary.json"]
    write_json(RESULTS / "manifest.json", {
        "protocol_sha256": digest, "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
        },
        "sha256": {p.as_posix(): core.sha256_file(p) for p in sorted(files)},
    })


if __name__ == "__main__":
    main()
