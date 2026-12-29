"""Compare risk rankings at matched entry exposure using v5 fixed five-session trades."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import continuous_spread_experiment as accounting
from scripts import sector_risk_features as features
from scripts import sector_risk_inference as inference
from scripts import sector_risk_rank as ranking
from scripts import sector_selection_draws as draws
from scripts import sector_selection_experiment as v5
from scripts import sector_selection_random as batch
from scripts import session_hedge_execution as execution
from scripts import session_hedge_experiment as v3
from scripts.build_bollerslev_core_features import sha256_file
from scripts.spread_return_experiment import write_json


PROTOCOL = Path("config/spread_return_v6.json")
RESULTS = Path("experiments/spread_return/v6")
OUT = Path("outputs/spread_return/v6")
ARMS = ["model", "variant"]


def verified(path, manifest):
    data._verify(path, manifest["sha256"][path.as_posix()])
    return path


def load_inputs():
    data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    spec = json.loads(PROTOCOL.read_bytes())
    source = spec["source"]
    path = Path(source["manifest"])
    audit = Path(source["top3_manifest"])
    data._verify(path, source["manifest_sha256"])
    data._verify(audit, source["top3_manifest_sha256"])
    previous = json.loads(path.read_bytes())
    data._verify(v5.PROTOCOL, previous["protocol_sha256"])
    for filename, digest in previous["sha256"].items():
        if filename.endswith(".py"):
            data._verify(Path(filename), digest)
    extension = json.loads(audit.read_bytes())
    old = pd.read_csv(verified(audit.parent / "overview.csv", extension))
    old_controls = pd.read_csv(verified(audit.parent / "controls.csv", extension))
    prior_spec, cfg, unit, panel, paths, prices, sessions, studies = v5.load_inputs()
    inputs = {}
    for name, (pairs, _) in studies.items():
        prior = pd.read_parquet(verified(v5.OUT / name / "daily_returns.parquet", previous))
        inputs[name] = (pairs, prior, old[old.study.eq(name)], old_controls[
            old_controls.study.eq(name) & old_controls.variant.eq("random3")
        ])
    return spec, prior_spec["controls"], cfg, unit, panel, paths, prices, sessions, inputs


def profile(pairs, weights, baseline):
    chosen = weights > 0
    ref = baseline > 0
    days = pairs.forecast_date
    gross = pairs.gross_factor * weights
    shares = gross / gross.groupby(days).transform("sum")
    avg = {}
    for col in ("sector_vol", "hedge_burden", "downside", "pair_vol", "expected_net"):
        available = pairs[col].notna()
        avg[col] = (pairs[col] * gross).sum() / gross[available].sum() if available.any() else np.nan
    return {
        "positions": int(chosen.sum()),
        "changed_dates": int(pd.Series(chosen != ref, index=pairs.index).groupby(days).any().sum()),
        "new_positions": int((chosen & ~ref).sum()),
        "mean_entry_hhi": shares.pow(2).groupby(days).sum().mean(),
        "peak_sector_share": shares.max(),
        "etf_gross_share": (pairs.hedge.abs() * weights).sum() / gross.sum(),
        **avg,
    }


def portfolios(pairs, actual, panel, paths, prices, sessions, calendar, cfg, folder):
    """Price individual books, including crossing between cohorts, and audit in batch."""
    names = pd.concat([
        panel[[col, "sector"]].rename(columns={col: "symbol"}) for col in ("stock", "benchmark")
    ]).drop_duplicates().set_index("symbol").sector
    if not names.index.is_unique:
        raise ValueError("Each symbol needs a single sector for attribution")
    costs = cfg["screen"]
    days, sectors, profiles = [], [], []
    for name, weights in actual.items():
        trades = pairs.assign(entry_weight=weights).loc[weights > 0]
        daily, pos = execution.execute(trades, paths, prices, sessions, calendar)
        v3.reconcile_targets(trades, panel, daily)
        net = accounting.charge_costs(daily, costs["cost_bps_per_side"], costs["borrow_rate"])
        sectors.append(v5.sector_stats(trades, pos, names, calendar, cfg).assign(variant=name))
        days.append(net.assign(variant=name))
        profiles.append(dict(profile(pairs, weights, actual["net"]), variant=name))
        pos.to_parquet(folder / f"{pairs.model.iloc[0]}_{name}_positions.parquet", index=False)
    replay = batch.simulate(pairs, np.stack(list(actual.values())), prices, sessions, calendar, cfg)
    error = 0.
    for field, values in replay.items():
        expected = np.stack([book[field] for book in days])
        np.testing.assert_allclose(values, expected, atol=1e-12, rtol=0.)
        error = max(error, float(np.abs(values - expected).max()))
    return (pd.concat(days, ignore_index=True), pd.concat(sectors, ignore_index=True),
            pd.DataFrame(profiles), error)


def controls(pairs, actual, books, prices, sessions, calendar, cfg, settings):
    count, seed = settings["paths"], settings["seed"]
    selected = actual["combined"]
    slots = np.minimum(3, pairs.available.to_numpy())
    amount = pairs.entry_weight.to_numpy() * pairs.available.to_numpy() / slots
    results, stats = [], []
    for name in ("random3", "shuffled3"):
        if name == "random3":
            take = draws.uniform_ranks(pairs, count, seed) <= slots
            targets = [key for key in actual if key != "all"]
        else:
            take = draws.shuffled_sets(pairs, selected > 0, count, seed + 1)
            targets = ["combined"]
        sizes = take * amount
        v5.check_controls(pairs, sizes, selected)
        simulated = batch.simulate(pairs, sizes, prices, sessions, calendar, cfg)
        for target in targets:
            observed = books[books.variant.eq(target)]
            stats.append(v5.random_summary(name, target, simulated, observed, cfg))
        results.append(calendar.assign(variant=name, **{k: v.mean(axis=0) for k, v in simulated.items()}))
        del simulated
    return pd.concat(results, ignore_index=True), pd.DataFrame(stats)


def performance(days, sectors, pairs, cfg):
    full = accounting.performance(days, cfg)
    pooled = v5.overview(days, full, pairs, cfg)
    annual = cfg["portfolio"]["annualization"]
    losses = days.net_return.clip(upper=0).pow(2).groupby([days.model, days.variant]).mean()
    pooled = pooled.join(np.sqrt(annual * losses).rename("downside_deviation"),
                         on=ARMS, validate="one_to_one")
    attributed = sectors.groupby(ARMS).net_return.sum()
    pd.testing.assert_series_equal(attributed, pooled.set_index(ARMS).annualized_net.sort_index(),
                                   check_names=False, check_exact=False, atol=1e-12, rtol=0.)
    return pooled, full


def check_reference(daily, pooled, archive, previous, random_reference):
    error = v3.check_archive(daily[daily.variant.eq("all")], archive, "all")
    if archive.variant.eq("top3").any():
        error = max(error, v3.check_archive(daily[daily.variant.eq("net")], archive, "top3"))
    now = pooled[pooled.variant.eq("net")].set_index("model").sort_index()
    before = previous.set_index("model").sort_index()
    columns = ["annualized_net", "annualized_volatility", "annualized_turnover",
               "mean_gross_exposure", "max_drawdown_on_reference"]
    np.testing.assert_allclose(now[columns], before[columns], rtol=1e-10, atol=1e-12)
    random = daily[daily.variant.eq("random3")].groupby("model").net_return.mean()
    np.testing.assert_allclose(random * 252, random_reference.set_index("model").mean_net.sort_index(),
                               rtol=0., atol=1e-12)
    return error


def study(name, spec, draws_cfg, cfg, unit, panel, paths, prices, sessions, inputs):
    candidates, archive, previous, random_reference = inputs
    frame = ranking.rank(features.build(candidates, prices, sessions, spec["risk"]))
    variants = spec["ranking"]["variants"]
    calendar = data.study_calendar(cfg, name, sessions)
    paths = paths[paths.fold.isin(calendar.fold.unique())]
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    books, attribution, diagnostics, picks, simulations = [], [], [], [], []
    errors = []
    for model in "AB":
        block = frame[frame.model.eq(model)].reset_index(drop=True)
        actual = ranking.allocate(block, unit, variants)
        days, sectors, profile_table, error = portfolios(
            block, actual, panel, paths, prices, sessions, calendar, cfg, folder
        )
        errors.append(error)
        paths_mean, stats = controls(block, actual, days, prices, sessions, calendar, cfg, draws_cfg)
        books.extend([days.assign(model=model), paths_mean.assign(model=model)])
        simulations.append(stats.assign(model=model))
        diagnostics.append(profile_table.assign(model=model))
        attribution.append(sectors.assign(model=model))
        picks.append(block.assign(**{f"size_{k}": v for k, v in actual.items()}))
    daily, sector, profiles, candidates, controls_table = [
        pd.concat(frames, ignore_index=True)
        for frames in (books, attribution, diagnostics, picks, simulations)
    ]
    daily.to_parquet(folder / "daily_returns.parquet", index=False)
    candidates.to_parquet(folder / "candidates.parquet", index=False)
    traded = daily[daily.variant.isin([*variants, "all"])]
    overview, portfolio = performance(traded, sector, candidates, cfg)
    checks = {
        "max_v5_daily_error": check_reference(daily, overview, archive, previous, random_reference),
        "max_batch_error": max(errors),
        "min_vol_obs": int(frame.vol_obs.min()), "min_pair_obs": int(frame.pair_obs.min()),
        "missing_or_zero_risk": int((~frame[list(ranking.FACTORS.values())].gt(0)).any(axis=1).sum()),
    }
    tests = inference.comparisons(daily, cfg, [*variants, "all", "random3", "shuffled3"])
    print(name, overview[["model", "variant", "annualized_net", "net_sharpe", "annualized_volatility",
                          "max_drawdown_on_reference", "through_2025"]].round(5).to_string(index=False),
          sep="\n", flush=True)
    return checks, {"overview": overview, "portfolio": portfolio, "sectors": sector,
                    "comparisons": tests, "selection": profiles, "controls": controls_table}


def decision(overview, tests):
    main = overview[overview.study.eq("primary")].set_index(ARMS)
    long = overview[overview.study.eq("long_ab")].set_index(ARMS)
    primary = tests[tests.study.eq("primary") & tests.block_sessions.eq(10)]
    result = {}
    for model in "AB":
        diff = primary[primary.candidate.eq(model + "_combined") & primary.base.eq(model + "_net")]
        ref, combined = main.loc[(model, "net")], main.loc[(model, "combined")]
        extended = long.loc[(model, "combined")]
        result[model] = {
            "supported": bool(combined.annualized_net > 0 and diff.sharpe_ci_low.item() > 0),
            "promising": bool(min(combined.annualized_net, combined.through_2025,
                                  extended.annualized_net, extended.through_2025) > 0
                              and combined.net_sharpe > ref.net_sharpe
                              and combined.max_drawdown_on_reference >= ref.max_drawdown_on_reference),
        }
    return result


def save_tables(tables, results, out, protocol, files, report):
    results.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(results / f"{key}.csv", index=False, float_format="%.12g", lineterminator="\n")
    write_json(results / "summary.json", {
        "protocol_sha256": sha256_file(protocol), **report,
        "overview": accounting.records(tables["overview"]),
    })
    artifacts = [*files, *out.rglob("*.parquet"), *results.glob("*.csv"), results / "summary.json"]
    write_json(results / "manifest.json", {
        "protocol_sha256": sha256_file(protocol),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__},
        "sha256": {path.as_posix(): sha256_file(path) for path in sorted(artifacts)},
    })


def main():
    spec, draws_cfg, cfg, unit, panel, paths, prices, sessions, studies = load_inputs()
    tables, checks = {}, {}
    for name, inputs in studies.items():
        checks[name], frames = study(name, spec, draws_cfg, cfg, unit, panel, paths, prices, sessions,
                                     inputs)
        for key, frame in frames.items():
            tables.setdefault(key, []).append(frame.assign(study=name))
    tables = {k: pd.concat(frames, ignore_index=True) for k, frames in tables.items()}
    report = {"checks": checks, "decision": decision(tables["overview"], tables["comparisons"])}
    save_tables(tables, RESULTS, OUT, PROTOCOL, Path("scripts").glob("sector_risk_*.py"), report)


if __name__ == "__main__":
    main()
