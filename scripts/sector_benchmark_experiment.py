"""Experiment 11: rank sectors while preserving each model's archived stock pairs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import continuous_spread_experiment as accounting
from scripts import sector_benchmark_inference as inference
from scripts import sector_benchmark_inputs as inputs
from scripts import sector_benchmark_rules as rules
from scripts import sector_risk_experiment as v6
from scripts import sector_selection_experiment as v5
from scripts import sector_selection_random as batch
from scripts import stock_benchmark_experiment as v9


PROTOCOL = Path("config/spread_return_v11.json")
RESULTS = Path("experiments/spread_return/v11")
OUT = Path("outputs/spread_return/v11")
KEYS = ["fold", "trade_date"]
PRIMARY = ("random", "profit", "momentum", "reversal")


def load_design():
    data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    spec = json.loads(PROTOCOL.read_bytes())
    data._verify(data.PROTOCOL, spec["sources"]["v2_protocol_sha256"])
    data._verify(inputs.MANIFEST, spec["sources"]["v10_manifest_sha256"])
    data._verify(v6.RESULTS / "manifest.json", spec["sources"]["v6_manifest_sha256"])
    cfg = json.loads(data.PROTOCOL.read_bytes())
    return spec, cfg


def load_prior():
    """Read the earlier 30-name study, keeping its January warmup out of evaluated P&L."""
    manifest = json.loads((v6.RESULTS / "manifest.json").read_bytes())
    for name, digest in manifest["sha256"].items():
        if name.endswith(".py"):
            data._verify(Path(name), digest)
    _, _, cfg, _, panel, paths, prices, sessions, _ = v6.load_inputs()
    folder = v6.OUT / "primary"
    pairs = pd.read_parquet(v6.verified(folder / "candidates.parquet", manifest))
    saved = pd.read_parquet(v6.verified(folder / "daily_returns.parquet", manifest))
    calendar = data.study_calendar(cfg, "primary", sessions)
    panel = panel[panel.fold.isin(calendar.fold)]
    paths = paths[paths.fold.isin(calendar.fold)]
    return panel, paths, prices, sessions, calendar, {"prior": (pairs, saved[saved.variant.eq("net")])}, {}


def check_daily(daily, archive):
    """Match all previously published daily metrics, by date rather than row position."""
    fields = ["gross_exposure", "max_abs_weight", "turnover", "gross_return", "intraday_return",
              "overnight_return", "short_dollar_days", "etf_turnover", "trading_cost", "borrow_cost",
              "net_return"]
    left = daily.set_index(KEYS).sort_index()[fields]
    right = archive.set_index(KEYS).sort_index()[fields]
    if not left.index.is_unique or not right.index.is_unique:
        raise ValueError("Duplicate daily portfolio observation")
    pd.testing.assert_index_equal(left.index, right.index)
    np.testing.assert_allclose(left, right, atol=1e-12, rtol=0.)
    return float((left - right).abs().max().max())


def random_results(label, sim, observed, cfg):
    """Summarize separately costed paths. Use their mean only in the paired comparison."""
    rows = []
    gross = sim["gross_return"].sum(axis=1)
    turnover = sim["turnover"].sum(axis=1)
    short = sim["short_dollar_days"].sum(axis=1)
    exposure = sim["gross_exposure"].mean(axis=1)
    scale = cfg["portfolio"]["annualization"] / len(observed)
    for bps in cfg["portfolio"]["cost_grid_bps"]:
        for rate in cfg["portfolio"]["borrow_grid"]:
            net = gross - bps * turnover / 10000 - rate * short / 365
            model = accounting.charge_costs(observed, bps, rate).net_return.sum()
            low, mid, high = np.quantile(net, [.025, .5, .975])
            if bps == cfg["screen"]["cost_bps_per_side"] and rate == cfg["screen"]["borrow_rate"]:
                np.testing.assert_allclose(net, sim["net_return"].sum(axis=1), rtol=0., atol=1e-12)
            rows.append(dict(variant=label, cost_bps=bps, borrow_rate=rate, paths=len(net),
                             model_net=model, mean_net=net.mean(), p025_net=low, median_net=mid,
                             p975_net=high, annualized_mean=net.mean()*scale,
                             fraction_beaten=(net < model).mean(), mean_gross_exposure=exposure.mean(),
                             fraction_beaten_per_gross=(net/exposure < model/observed.gross_exposure.mean()).mean(),
                             mean_turnover=turnover.mean(), mean_peak_weight=sim["max_abs_weight"].max(axis=1).mean()))
    return pd.DataFrame(rows)


def study_model(model, candidates, saved, market, spec, cfg, name, folder):
    panel, paths, prices, sessions, full_calendar = market
    symbols = pd.concat([panel[[col, "sector"]].rename(columns={col: "symbol"})
                         for col in ("stock", "benchmark")]).drop_duplicates().set_index("symbol").sector
    if not symbols.index.is_unique:
        raise ValueError("Stocks and ETFs must have unique sector assignments")
    dates = spec["studies"][name]
    full = rules.validate(candidates[candidates.model.eq(model)])
    calendar = full_calendar[full_calendar.trade_date.between(dates["start"], dates["end"])].reset_index(drop=True)
    history = rules.history(full, panel, paths, prices, sessions, full_calendar, cfg, symbols)
    history.to_parquet(folder / f"{model}_history.parquet")
    pairs = full[full.forecast_date.isin(calendar.trade_date)].reset_index(drop=True)
    if len(calendar) != dates["days"] or len(pairs) != 5 * dates["entries"]:
        raise ValueError("Evaluation calendar or candidate coverage changed")
    ranked = rules.rank(pairs, history, prices, sessions, spec["windows"])
    weights = rules.allocations(ranked)
    archive = saved[saved.model.eq(model)]
    # For the historical check, first verify the untrimmed archive before restarting flat.
    if name == "prior":
        original, _ = v9.execute(full.assign(entry_weight=full.size_net), panel, paths, prices,
                                 sessions, full_calendar, cfg)
        original_error = check_daily(original, archive)
    daily, sectors, profiles = {}, [], []
    for key, values in weights.items():
        ranked["weight_" + key] = values
        trades = ranked.assign(entry_weight=values).loc[values > 0]
        book, pos = v9.execute(trades, panel, paths, prices, sessions, calendar, cfg)
        if name != "prior" and key == "model":
            original_error = check_daily(book, archive)
        # Compare the portfolio cash flows and verify the actual sector allocations.
        gross = trades.entry_weight * trades.gross_factor
        np.testing.assert_allclose(gross, .10 / (5 if key == "all" else 3), atol=1e-14, rtol=0.)
        daily[key] = book
        stats = v5.sector_stats(trades, pos, symbols, calendar, cfg)
        stats["period_net"] = stats.net_return * len(book) / cfg["portfolio"]["annualization"]
        np.testing.assert_allclose(stats.period_net.sum(), book.net_return.sum(), atol=1e-12, rtol=0.)
        sectors.append(stats.assign(variant=key))
        kept = ranked.size_net.gt(0).to_numpy()
        added = (values > 0) & ~kept
        profiles.append(dict(variant=key, entries=len(trades), dates=trades.forecast_date.nunique(),
                             changed_dates=ranked.loc[added, "forecast_date"].nunique(),
                             replacement_entries=int(added.sum()), unique_pairs=trades.groupby(["long", "short"]).ngroups,
                             calibration_fallback_dates=trades.loc[trades.recent_fallback, "forecast_date"].nunique()))
    ranked.to_parquet(folder / f"{model}_selections.parquet", index=False)
    replay = batch.simulate(ranked, np.stack(list(weights.values())), prices, sessions, calendar, cfg)
    replay_error = 0.
    for field, actual in replay.items():
        expected = np.stack([d[field] for d in daily.values()])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.)
        replay_error = max(replay_error, float(np.max(np.abs(actual - expected))))
    controls = []
    for label, allocation in rules.random_weights(ranked, spec["random"]):
        sim = batch.simulate(ranked, allocation, prices, sessions, calendar, cfg)
        controls.append(random_results(label, sim, daily["model"], cfg))
        daily[label] = calendar.assign(**{k: v.mean(axis=0) for k, v in sim.items()})
        del sim
    checks = dict(max_original_daily_error=original_error, max_batch_error=replay_error,
                  warmup_sessions=int(full_calendar.trade_date.lt(dates["start"]).sum()),
                  evaluation_sessions=len(calendar), entry_dates=pairs.forecast_date.nunique())
    return checks, dict(daily=pd.concat([v.assign(variant=k) for k, v in daily.items()]),
                        sectors=pd.concat(sectors), selection=pd.DataFrame(profiles), controls=pd.concat(controls))


def study(name, market, archive, spec, cfg):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    checks, tables = {}, {}
    for model in "AB":
        checks[model], results = study_model(model, *archive, market, spec, cfg, name, folder)
        for key, frame in results.items():
            tables.setdefault(key, []).append(frame.assign(model=model))
    tables = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
    daily = tables.pop("daily")
    daily.to_parquet(folder / "daily.parquet", index=False)
    tables["comparisons"] = inference.comparisons(daily, cfg)
    tables["monthly"] = daily.assign(month=daily.trade_date.dt.strftime("%Y-%m")).groupby(
        ["model", "variant", "month"], as_index=False).agg(
        days=("trade_date", "size"), net=("net_return", "sum"), gross=("gross_return", "sum"),
        exposure=("gross_exposure", "mean"))
    regular = daily[~daily.variant.isin(["random", "shuffled"])]
    portfolio = accounting.performance(regular, cfg)
    tables["portfolio"] = portfolio
    selected = portfolio[portfolio.fold.eq("pooled")
                         & portfolio.cost_bps.eq(cfg["screen"]["cost_bps_per_side"])
                         & portfolio.borrow_rate.eq(cfg["screen"]["borrow_rate"])]
    tables["overview"] = selected.merge(tables["selection"], on=["model", "variant"], validate="one_to_one")
    print(name, "period net", selected.pivot(index="variant", columns="model", values="total_net"), flush=True)
    return checks, tables


def decision(overview, comparisons):
    results = {}
    for model in "AB":
        rows = comparisons.loc[comparisons.study.eq("expanded") & comparisons.block_sessions.eq(10)
                               & comparisons.candidate.eq(model + "_model")
                               & comparisons.base.isin([model + "_" + rule for rule in PRIMARY])]
        if len(rows) != len(PRIMARY) or not rows.base.is_unique or rows.ci_low.isna().any():
            raise ValueError("Missing a primary sector comparison")
        net = overview.loc[overview.study.eq("expanded") & overview.model.eq(model)
                           & overview.variant.eq("model"), "total_net"].item()
        results[model] = bool(net > 0 and rows.ci_low.gt(0).all())
    return results


def main():
    spec, cfg = load_design()
    if not (inputs.SOURCE / "audit.json").is_file():
        inputs.prepare_v10()
    checks, tables = {}, {}
    for loader in (inputs.load_v10, load_prior):
        panel, paths, prices, sessions, calendar, archives, audit = loader()
        if audit:
            checks["input_replay"] = audit
        for name, archive in archives.items():
            checks[name], frames = study(name, (panel, paths, prices, sessions, calendar), archive, spec, cfg)
            for label, frame in frames.items():
                tables.setdefault(label, []).append(frame.assign(study=name))
    tables = {key: pd.concat(values, ignore_index=True) for key, values in tables.items()}
    result = {"checks": checks, "supported": decision(tables["overview"], tables["comparisons"])}
    v6.save_tables(tables, RESULTS, OUT, PROTOCOL, Path("scripts").glob("sector_benchmark_*.py"), result)
    print("Supported", result["supported"])


if __name__ == "__main__":
    main()
