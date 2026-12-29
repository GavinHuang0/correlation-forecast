"""Experiment 9: isolate stock selection on common sector dates and dollar budgets."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import continuous_spread_experiment as accounting
from scripts import sector_risk_experiment as v6
from scripts import sector_selection_experiment as v5
from scripts import session_hedge_execution as execution
from scripts import session_hedge_experiment as v3
from scripts import stock_benchmark_inference as inference
from scripts import stock_benchmark_random as random_books
from scripts import stock_benchmark_rules as rules


PROTOCOL = Path("config/spread_return_v9.json")
OUT = Path("outputs/spread_return/v9")
RESULTS = Path("experiments/spread_return/v9")


def load_inputs():
    data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    spec = json.loads(PROTOCOL.read_bytes())
    manifest = Path(spec["source"]["manifest"])
    data._verify(manifest, spec["source"]["manifest_sha256"])
    previous = json.loads(manifest.read_bytes())
    data._verify(v6.PROTOCOL, previous["protocol_sha256"])
    for filename, digest in previous["sha256"].items():
        if filename.endswith(".py"):
            data._verify(Path(filename), digest)
    _, _, cfg, unit, panel, paths, prices, sessions, studies = v6.load_inputs()
    archives = {}
    for name in studies:
        folder = v6.OUT / name
        picks = pd.read_parquet(v6.verified(folder / "candidates.parquet", previous))
        saved = pd.read_parquet(v6.verified(folder / "daily_returns.parquet", previous))
        archives[name] = picks, saved
    return spec, cfg, unit, panel, paths, prices, sessions, archives


def execute(trades, panel, paths, prices, sessions, calendar, cfg):
    daily, positions = execution.execute(trades, paths, prices, sessions, calendar)
    v3.reconcile_targets(trades, panel, daily)
    cost = cfg["screen"]
    return accounting.charge_costs(daily, cost["cost_bps_per_side"], cost["borrow_rate"]), positions


def verify_native(books, schedule, saved):
    """Check all daily observations of every portfolio also run in v6."""
    variant = "all" if schedule == "all" else "net"
    models = "AB" if schedule == "all" else schedule[0]
    original = saved[saved.model.isin(list(models))]
    replay = pd.concat([books[key].assign(model=key) for key in models], ignore_index=True)
    return v3.check_archive(replay, original, variant)


def verify_opposites(first, second):
    for field in ["gross_return", "intraday_return", "overnight_return"]:
        np.testing.assert_allclose(first[field], -second[field], atol=1e-14, rtol=0.)
    for field in ["turnover", "trading_cost", "gross_exposure"]:
        np.testing.assert_allclose(first[field], second[field], atol=1e-14, rtol=0.)


def random_results(simulations, books, calendar, cfg):
    """Summarize separately costed paths before taking the daily cross-path mean."""
    annual = cfg["portfolio"]["annualization"]
    net = simulations["net_return"]
    raw = simulations["gross_return"].mean(axis=1) * annual
    turnover = simulations["turnover"].mean(axis=1) * annual
    short = simulations["short_dollar_days"].mean(axis=1) * annual / 365
    vol = net.std(axis=1, ddof=1) * np.sqrt(annual)
    capital = simulations["gross_exposure"].mean(axis=1)
    earlier = net[:, calendar.trade_date.lt("2026-01-01").to_numpy()].mean() * annual
    rows = []
    for rate in cfg["portfolio"]["borrow_grid"]:
        for side in cfg["portfolio"]["cost_grid_bps"]:
            values = raw - side * turnover / 10000 - rate * short
            low, median, high = np.quantile(values, [.025, .5, .975])
            row = {"cost_bps": side, "borrow_rate": rate, "paths": len(net),
                   "mean_net": values.mean(), "p025_net": low, "median_net": median,
                   "p975_net": high, "mean_gross": raw.mean(), "mean_turnover": turnover.mean(),
                   "mean_gross_exposure": capital.mean()}
            if side == cfg["screen"]["cost_bps_per_side"] and rate == cfg["screen"]["borrow_rate"]:
                np.testing.assert_allclose(values, net.mean(axis=1) * annual, atol=1e-12, rtol=0.)
                row.update(mean_path_volatility=vol.mean(), mean_net_through_2025=earlier)
                for picker, result in books.items():
                    observed = result.net_return.mean() * annual
                    row[picker + "_fraction_beaten"] = (values < observed).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def overlap(trades):
    rows = []
    for left, right in combinations(["A", "B", "reversal", "momentum"], 2):
        x, y = trades[left], trades[right]
        pd.testing.assert_frame_equal(x[rules.SLOT + ["budget"]], y[rules.SLOT + ["budget"]])
        same_long = x.long.eq(y.long)
        same_short = x.short.eq(y.short)
        rows.append({"picker": left, "comparison": right, "entries": len(x),
                     "same_pair": (same_long & same_short).mean(),
                     "same_long": same_long.mean(), "same_short": same_short.mean(),
                     "opposite_pair": (x.long.eq(y.short) & x.short.eq(y.long)).mean()})
    return pd.DataFrame(rows)


def persistence_check(universe, schedule, prices, sessions, calendar, cfg, settings, books, choices):
    """Post-hoc exposure diagnostic, separate from the locked independent random draws."""
    annual = cfg["portfolio"]["annualization"]
    rows = []
    for model in "AB":
        sims = random_books.simulate(universe, schedule, prices, sessions, calendar, cfg, settings,
                                     template=choices[model])
        net = sims["net_return"].mean(axis=1) * annual
        exposure = sims["gross_exposure"].mean(axis=1)
        target = books[model].net_return.mean() * annual
        actual = books[model].gross_exposure.mean()
        lo, hi = np.quantile(net, [.025, .975])
        rows.append({"variant": model, "paths": len(net), "model_net": target,
                     "model_exposure": actual, "mean_exposure": exposure.mean(),
                     "mean_net": net.mean(), "p025_net": lo, "p975_net": hi,
                     "fraction_beaten": (target > net).mean(),
                     "mean_turnover": sims["turnover"].mean() * annual,
                     "mean_path_volatility": sims["net_return"].std(axis=1, ddof=1).mean() * np.sqrt(annual),
                     "fraction_beaten_per_gross": (target / actual > net / exposure).mean()})
    return pd.DataFrame(rows)


def run_schedule(name, schedule, universe, choices, saved, panel, paths, prices,
                 sessions, calendar, cfg, settings, folder):
    names = pd.concat([
        panel[[col, "sector"]].rename(columns={col: "symbol"}) for col in ("stock", "benchmark")
    ]).drop_duplicates().set_index("symbol").sector
    if not names.index.is_unique:
        raise ValueError("Sector attribution requires disjoint symbol sets")
    books, trades, sectors = {}, {}, []
    for picker, selected in choices.items():
        trades[picker] = rules.size(schedule, selected, universe)
        days, pos = execute(trades[picker], panel, paths, prices, sessions, calendar, cfg)
        books[picker] = days
        attribution = v5.sector_stats(trades[picker], pos, names, calendar, cfg)
        np.testing.assert_allclose(attribution.net_return.sum(), days.net_return.mean() *
                                   cfg["portfolio"]["annualization"], atol=1e-12, rtol=0.)
        sectors.append(attribution.assign(variant=picker))
    checks = {"max_v6_daily_error": verify_native(books, name, saved), "entries": len(schedule)}
    for suffix in ["", "_twenty", "_intraday"]:
        verify_opposites(books["reversal" + suffix], books["momentum" + suffix])
    pd.concat([x.assign(variant=k) for k, x in trades.items()], ignore_index=True).to_parquet(
        folder / f"{name}_orders.parquet", index=False
    )

    # One full path is also priced through the independent, per-symbol v3 execution model.
    sims = random_books.simulate(universe, schedule, prices, sessions, calendar, cfg, settings)
    sample = random_books.draw_path(universe, schedule, settings)
    replay, _ = execute(sample, panel, paths, prices, sessions, calendar, cfg)
    checks["max_random_replay_error"] = max(
        float(np.abs(replay[field].to_numpy() - values[0]).max()) for field, values in sims.items()
    )
    if checks["max_random_replay_error"] > 1e-12:
        raise ValueError("Random path mismatch")
    distribution = random_results(sims, books, calendar, cfg)
    books["random"] = calendar.assign(**{field: values.mean(axis=0) for field, values in sims.items()})
    del sims
    persistence = persistence_check(universe, schedule, prices, sessions, calendar, cfg, settings,
                                    books, choices)
    daily = pd.concat([days.assign(variant=k) for k, days in books.items()], ignore_index=True)
    daily.to_parquet(folder / f"{name}_daily.parquet", index=False)
    tests = []
    for window in rules.SIGNALS:
        suffix = "" if window == "five" else "_" + window
        aliases = {"reversal" + suffix: "reversal", "momentum" + suffix: "momentum"}
        frame = daily[daily.variant.isin(["A", "B", "random", *aliases])]
        table = inference.comparisons(frame.assign(variant=frame.variant.replace(aliases)), cfg)
        if suffix:
            table = table[table.candidate.isin(aliases.values()) | table.base.isin(aliases.values())]
        tests.append(table.assign(signal=window))
    regular = daily[~daily.variant.eq("random")].assign(model=name)
    portfolio = accounting.performance(regular, cfg).drop(columns="model")
    costs = cfg["screen"]
    pooled = portfolio[portfolio.cost_bps.eq(costs["cost_bps_per_side"])
                       & portfolio.borrow_rate.eq(costs["borrow_rate"]) & portfolio.fold.eq("pooled")]
    prior = regular[regular.trade_date.lt("2026-01-01")].groupby("variant").net_return.mean()
    pooled = pooled.join((prior * cfg["portfolio"]["annualization"]).rename("through_2025"),
                         on="variant", validate="one_to_one")
    pooled["net_per_mean_gross"] = pooled.annualized_net / pooled.mean_gross_exposure
    return checks, {"overview": pooled, "portfolio": portfolio, "comparisons": pd.concat(tests),
                    "random": distribution, "sectors": pd.concat(sectors), "overlap": overlap(trades),
                    "persistence": persistence}


def decision(tests):
    primary = tests[tests.study.eq("primary") & tests.signal.eq("five") & tests.block_sessions.eq(10)]
    result = {}
    for model in "AB":
        selected = primary[primary.schedule.eq(model + "_sectors") & primary.candidate.eq(model)
                           & primary.base.isin(["reversal", "momentum", "random"])]
        if len(selected) != 3 or not selected.base.is_unique or not selected.folds_total.eq(5).all():
            raise ValueError("Incomplete primary comparison")
        result[model] = bool((selected.ci_low.gt(0) & selected.folds_improved.ge(3)).all())
    return result


def main():
    spec, cfg, unit, panel, paths, prices, sessions, archives = load_inputs()
    checks, tables = {}, {}
    for study, (pairs, saved) in archives.items():
        folder = OUT / study
        folder.mkdir(parents=True, exist_ok=True)
        calendar = data.study_calendar(cfg, study, sessions)
        current = panel[panel.fold.isin(calendar.fold.unique())]
        current_paths = paths[paths.fold.isin(calendar.fold.unique())]
        universe = rules.signals(current, prices, sessions, spec["signals"])
        universe.to_parquet(folder / "signals.parquet", index=False)
        allocations = rules.schedules(pairs, unit)
        choices = {m: pairs.loc[pairs.model.eq(m), rules.SLOT + ["long", "short"]] for m in "AB"}
        for key, signal in rules.SIGNALS.items():
            suffix = "" if key == "five" else "_" + key
            for name, picks in rules.simple_pairs(universe, signal).items():
                choices[name + suffix] = picks
        checks[study] = {}
        for name in spec["schedules"]:
            result, frames = run_schedule(name, allocations[name], universe, choices, saved,
                                          current, current_paths, prices, sessions, calendar, cfg,
                                          spec["random"], folder)
            checks[study][name] = result
            for key, frame in frames.items():
                tables.setdefault(key, []).append(frame.assign(schedule=name, study=study))
            metrics = frames["overview"].set_index("variant").annualized_net
            metrics = metrics.loc[["A", "B", "reversal", "momentum"]].copy()
            dist = frames["random"]
            metrics.loc["random"] = dist.loc[dist.mean_path_volatility.notna(), "mean_net"].item()
            print(study, name, (metrics * 100).round(3).to_dict(), flush=True)
    tables = {key: pd.concat(frames, ignore_index=True) for key, frames in tables.items()}
    report = {"checks": checks, "supported": decision(tables["comparisons"])}
    v6.save_tables(tables, RESULTS, OUT, PROTOCOL, Path("scripts").glob("stock_benchmark_*.py"), report)


if __name__ == "__main__":
    main()
