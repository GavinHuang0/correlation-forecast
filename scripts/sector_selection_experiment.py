"""V5 matched sector-selection experiment, accounting and concentration diagnostics."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import continuous_spread_experiment as accounting
from scripts import matched_spread_experiment as v4
from scripts import sector_selection as selection
from scripts import sector_selection_inference as inference
from scripts import sector_selection_random as random_books
from scripts import session_hedge_execution as execution
from scripts import session_hedge_experiment as v3
from scripts.build_bollerslev_core_features import sha256_file
from scripts.spread_return_experiment import write_json


PROTOCOL = Path("config/spread_return_v5.json")
RESULTS = Path("experiments/spread_return/v5")
OUT = Path("outputs/spread_return/v5")
ARM = ["model", "variant"]


def load_inputs():
    data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    spec = json.loads(PROTOCOL.read_bytes())
    source = spec["source"]
    path = Path(source["manifest"])
    data._verify(path, source["manifest_sha256"])
    manifest = json.loads(path.read_bytes())
    data._verify(v4.PROTOCOL, manifest["protocol_sha256"])
    previous, cfg, panel, paths, prices, sessions, archives = v4.load_inputs()
    for file, digest in manifest["sha256"].items():
        if file.endswith(".py"):
            data._verify(Path(file), digest)

    def verify(file):
        data._verify(file, manifest["sha256"][file.as_posix()])
        return file

    cal = pd.read_csv(verify(v4.RESULTS / "calibration.csv"))
    inputs = {}
    for name in cfg["studies"]:
        folder = v4.OUT / name
        pairs = pd.read_parquet(verify(folder / "pairs.parquet"))
        predictions = archives[name]["split_predictions"]
        cols = selection.STOCK + ["score", "rolling_beta", "sector", "benchmark"]
        candidates = selection.opportunities(pairs, predictions[cols], cal[cal.study.eq(name)], cfg)
        prior = pd.read_parquet(verify(folder / "daily_returns.parquet"))
        inputs[name] = (candidates, prior)
    return spec, cfg, previous["portfolio"]["gross_per_sector"], panel, paths, prices, sessions, inputs


def sector_stats(trades, pos, names, calendar, cfg):
    table = v3.sector_contributions(pos, names, calendar, cfg)
    table["net_excluding_sector"] = table.net_return.sum() - table.net_return
    counts = trades.groupby("sector").size()
    table["entries"] = table.sector.map(counts).fillna(0).astype(int)
    total = (trades.entry_weight * trades.gross_factor).groupby(trades.sector).sum()
    table["share_entry_gross"] = table.sector.map(total / total.sum()).fillna(0.)
    return table


def selection_quality(pairs, panel):
    """Gross and net diagnostics per dollar of original gross, after choices are frozen."""
    key = ["fold", "forecast_date", "stock"]
    labels = panel.set_index(key).actual_return
    realized = np.zeros(len(pairs))
    for side, sign in (("long", 1), ("short", -1)):
        index = pd.MultiIndex.from_frame(pairs[["fold", "forecast_date", side]])
        realized += sign * labels.reindex(index).to_numpy()
    if not np.isfinite(realized).all():
        raise ValueError("Missing five-session label")
    # These stand-alone estimates use entry costs. Portfolio results charge realized costs.
    measured = pairs.assign(realized_gross=realized / pairs.gross_factor)
    measured["realized_less_entry_cost_estimate"] = measured.realized_gross - measured.expected_cost
    rows = []
    for label, frame in [("all", measured), ("calibrated", measured[~measured.recent_fallback])]:
        stats = frame.groupby(["model", "rank"], as_index=False).agg(
            pairs=("rank", "size"), expected_net=("expected_net", "mean"),
            realized_gross=("realized_gross", "mean"),
            realized_less_entry_cost_estimate=("realized_less_entry_cost_estimate", "mean"),
        )
        rows.append(stats.assign(sample=label))
    return pd.concat(rows, ignore_index=True)


def random_summary(name, target, returns, observed, cfg):
    """Quantiles describe different selections on these dates, not future returns."""
    annual = cfg["portfolio"]["annualization"]
    values = returns["net_return"]
    net = values.mean(axis=1) * annual
    candidate = observed.net_return.mean() * annual
    lo, median, hi = np.quantile(net, [.025, .5, .975])
    return {
        "variant": name, "candidate": target, "paths": len(net),
        "candidate_net": candidate, "mean_net": net.mean(), "p025_net": lo,
        "median_net": median, "p975_net": hi, "fraction_beaten": (net < candidate).mean(),
        "mean_annualized_volatility": values.std(axis=1, ddof=1).mean() * np.sqrt(annual),
        "mean_gross": returns["gross_exposure"].mean(),
        "mean_peak_symbol": returns["max_abs_weight"].max(axis=1).mean(),
    }


def check_controls(pairs, weights, target):
    """Every random path matches the chosen count and total gross at every entry."""
    starts = np.flatnonzero(~pairs.forecast_date.duplicated().to_numpy())
    if not pairs.forecast_date.is_monotonic_increasing:
        raise ValueError("Nonchronological entry dates")
    gross = pairs.gross_factor.to_numpy()
    slots = np.add.reduceat((target > 0).astype(int), starts)
    budgets = np.add.reduceat(target * gross, starts)
    counts = np.add.reduceat(weights > 0, starts, axis=1, dtype=int)
    if not np.all(counts == slots):
        raise ValueError("Unmatched random sector counts")
    observed = np.add.reduceat(weights * gross, starts, axis=1)
    if not np.allclose(observed, budgets, atol=1e-14, rtol=0.):
        raise ValueError("Unmatched random gross")


def run_books(pairs, settings, sizes, unit, panel, paths, prices, sessions, calendar, cfg, folder):
    model = pairs.model.iloc[0]
    actual = selection.weights(pairs, unit, sizes)
    names = pd.concat([
        panel[[col, "sector"]].rename(columns={col: "symbol"}) for col in ("stock", "benchmark")
    ]).drop_duplicates().set_index("symbol").sector
    if not names.index.is_unique:
        raise ValueError("Shared sector symbols")
    books, sectors, diagnostics = {}, [], []
    costs = cfg["screen"]
    for name, weights in actual.items():
        trades = pairs.assign(entry_weight=weights).loc[weights > 0]
        daily, pos = execution.execute(trades, paths, prices, sessions, calendar)
        v3.reconcile_targets(trades, panel, daily)
        net = accounting.charge_costs(daily, costs["cost_bps_per_side"], costs["borrow_rate"])
        books[name] = net
        sectors.append(sector_stats(trades, pos, names, calendar, cfg).assign(variant=name))
        pos.to_parquet(folder / f"{model}_{name}_positions.parquet", index=False)

    # Reprice deterministic portfolios using the independent, batched random-path engine.
    replay = random_books.simulate(pairs, np.stack(list(actual.values())), prices, sessions,
                                   calendar, cfg)
    error = 0.
    for field, values in replay.items():
        expected = np.stack([book[field] for book in books.values()])
        np.testing.assert_allclose(values, expected, atol=1e-12, rtol=0.)
        error = max(error, float(np.abs(values - expected).max()))
    for name, target, weights in selection.controls(pairs, actual, settings):
        check_controls(pairs, weights, actual[target])
        simulated = random_books.simulate(pairs, weights, prices, sessions, calendar, cfg)
        diagnostics.append(random_summary(name, target, simulated, books[target], cfg))
        books[name] = calendar.assign(**{k: v.mean(axis=0) for k, v in simulated.items()})
        del simulated
    daily = pd.concat([book.assign(variant=name) for name, book in books.items()], ignore_index=True)
    picks = pairs.assign(**{f"size_{k}": v for k, v in actual.items()})
    return (daily.assign(model=model), pd.concat(sectors, ignore_index=True).assign(model=model),
            pd.DataFrame(diagnostics).assign(model=model), picks, error)


def overview(daily, portfolio, opportunities, cfg):
    costs = cfg["screen"]
    selected = portfolio[portfolio.cost_bps.eq(costs["cost_bps_per_side"])
                         & portfolio.borrow_rate.eq(costs["borrow_rate"])
                         & portfolio.fold.eq("pooled")].copy()
    fallback = opportunities.groupby(["model", "fold"]).recent_fallback.first()
    parts = daily.join(fallback, on=["model", "fold"], validate="many_to_one")
    annual = cfg["portfolio"]["annualization"]
    for key, include in [("through_2025", parts.trade_date.lt("2026-01-01")),
                         ("without_fallback", ~parts.recent_fallback)]:
        result = parts[include].groupby(ARM).net_return.mean() * annual
        selected = selected.join(result.rename(key), on=ARM, validate="one_to_one")
    return selected


def run_study(name, spec, cfg, unit, panel, paths, prices, sessions, inputs):
    pairs, reference = inputs
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    calendar = data.study_calendar(cfg, name, sessions)
    paths = paths[paths.fold.isin(calendar.fold.unique())]
    settings = spec["allocations"]
    sizes = [settings["primary_k"]]
    if name == "primary":
        sizes += settings["other_k_primary_only"]
    results = []
    for model in "AB":
        block = pairs[pairs.model.eq(model)].reset_index(drop=True)
        results.append(run_books(block, spec["controls"], sizes, unit, panel, paths, prices,
                                 sessions, calendar, cfg, folder))
    daily, sectors, controls, candidates = [
        pd.concat([result[i] for result in results], ignore_index=True) for i in range(4)
    ]
    checks = {"max_v4_error": v3.check_archive(daily[daily.variant.eq("all")], reference, "recent"),
              "max_batch_error": max(result[-1] for result in results)}
    daily.to_parquet(folder / "daily_returns.parquet", index=False)
    candidates.to_parquet(folder / "candidates.parquet", index=False)
    contrasts = inference.comparisons(daily, cfg)
    # Only individual strategies have meaningful volatilities and drawdowns here.
    # Random paths' risk is summarized before averaging in random_summary.
    strategies = daily[~daily.variant.str.startswith(("random", "shuffled"))]
    portfolio = accounting.performance(strategies, cfg)
    pooled = overview(strategies, portfolio, pairs, cfg)
    attributed = sectors.groupby(ARM).net_return.sum()
    pd.testing.assert_series_equal(attributed, pooled.set_index(ARM).annualized_net.sort_index(),
                                   check_names=False, check_exact=False, rtol=0., atol=1e-12)
    main = contrasts[contrasts.block_sessions.eq(cfg["inference"]["block_sessions"][0])]
    decision = {}
    for model in "AB":
        comparisons = main[main.candidate.eq(f"{model}_top2")
                           & main.base.isin([f"{model}_all", f"{model}_random2"])]
        decision[model] = bool(len(comparisons) == 2 and comparisons.ci_low.gt(0).all()
                               and (2 * comparisons.folds_improved > comparisons.folds_total).all())
    print(name, pooled[["model", "variant", "mean_gross_exposure", "annualized_net",
                        "through_2025", "without_fallback"]].round(5).to_string(index=False),
          sep="\n", flush=True)
    summary = {"checks": checks, "beats_both": decision, "pooled": accounting.records(pooled),
               "controls": accounting.records(controls)}
    return summary, {"overview": pooled, "portfolio": portfolio, "comparisons": contrasts,
                     "controls": controls, "sectors": sectors,
                     "ranking": selection_quality(pairs, panel)}


def main():
    spec, cfg, unit, panel, paths, prices, sessions, inputs = load_inputs()
    RESULTS.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(PROTOCOL)
    summary = {"protocol_sha256": digest, "studies": {}}
    tables = {}
    for name, archive in inputs.items():
        report, frames = run_study(name, spec, cfg, unit, panel, paths, prices, sessions, archive)
        summary["studies"][name] = report
        for key, frame in frames.items():
            tables.setdefault(key, []).append(frame.assign(study=name))
    write_json(RESULTS / "summary.json", summary)
    for key, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(
            RESULTS / f"{key}.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
    files = [*Path("scripts").glob("sector_selection*.py"), *OUT.rglob("*.parquet"),
             *RESULTS.glob("*.csv"), RESULTS / "summary.json"]
    write_json(RESULTS / "manifest.json", {
        "protocol_sha256": digest,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__},
        "sha256": {path.as_posix(): sha256_file(path) for path in sorted(files)},
    })


if __name__ == "__main__":
    main()
