"""Experiment 12: same-date A, B and A-sectors/B-stocks comparison.

Reuse the v10 stock and v11 sector simulators. Their independent constructions
of all three portfolios must agree on daily cash flows, charges and exposures.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_experiment as accounting
from scripts import sector_benchmark_experiment as v11
from scripts import sector_benchmark_rules as sectors
from scripts import universe_transfer_backtest as v10
from scripts.continuous_spread_execution import _check_calendar
from scripts.continuous_spread_inference import _align
from scripts.spread_return_inference import _sample_totals


ARMS = {"A": ("A_sectors", "A"), "B": ("B_sectors", "B"), "H": ("A_sectors", "B")}
STOCK_DRAWS = {"paths": 1000, "seed": 102026}
SECTOR_DRAWS = {"paths": 1000, "seed": 112026, "shuffle_seed": 112027}
WINDOWS = {"main": 20, "additional": 5}
PRIMARY = ("stock_random", "stock_momentum", "stock_reversal",
           "sector_random", "sector_profit", "sector_momentum", "sector_reversal")
SECONDARY = ("stock_permutation", "sector_shuffled", "sector_profit5",
             "sector_momentum5", "sector_reversal5", "all")
DATE = ["fold", "trade_date"]


def hybrid_pairs(pairs):
    """Apply A's three-sector decision to the corresponding B opportunities.

    expected_net and rank_net are the sector selector's inputs to v11. They
    describe the A pair. Preserve the B pair's separate forecasts for audit.
    The shadow book uses every B pair at 2% gross regardless of A's ranks.
    """
    if set(pairs.model) != {"A", "B"}:
        raise ValueError("Expected A and B candidates")
    a, b = (sectors.validate(pairs[pairs.model.eq(m)]) for m in "AB")
    keys = [*sectors.KEYS, "benchmark", "end_date"]
    if not a[keys].equals(b[keys]):
        raise ValueError("Mismatched stock and sector opportunity sets")
    fields = ["expected_net", "rank_net", "recent_fallback", "expected_gross", "expected_cost", "rank"]
    copied = {key: a[key] for key in fields if key in a}
    hybrid = b.rename(columns={key: "stock_" + key for key in copied})
    size = np.where(a.rank_net <= 3, sectors.BUDGET / 3 / b.gross_factor, 0.)
    return sectors.validate(hybrid.assign(model="H", size_net=size, **copied))


def comparisons(daily, cfg):
    """Resample the same complete dates for every contrast, including wind-down."""
    arms = [m + "_" + v for m in ARMS for v in ("model", *PRIMARY, *SECONDARY)]
    frame = daily.assign(arm=daily.model + "_" + daily.variant)
    pnl = _align(frame, DATE, "net_return", arms).assign(zero=0.)
    exposure = _align(frame, DATE, "gross_exposure", arms).assign(zero=0.)
    totals = pnl.sum()
    scale = cfg["portfolio"]["annualization"] / len(pnl)
    pairs = [(m, base) for m in ARMS for base in ("zero", *PRIMARY, *SECONDARY)]
    pairs += [("H", "A"), ("H", "B"), ("B", "A")]
    rows = []
    settings = cfg["inference"]
    for block in settings["block_sessions"]:
        rng = np.random.default_rng([settings["seed"], block])
        draws = _sample_totals(pnl, block, settings["resamples"], rng)
        for model, base in pairs:
            candidate = model + "_model"
            other = base + "_model" if base in ARMS else ("zero" if base == "zero" else model + "_" + base)
            estimate = totals[candidate] - totals[other]
            low, high = np.quantile(draws[candidate] - draws[other], [.025, .975])
            gap = exposure[candidate] - exposure[other]
            rows.append(dict(candidate=model, base=base, block_sessions=block, primary=base in PRIMARY,
                             period_estimate=estimate, period_ci_low=low, period_ci_high=high,
                             estimate=estimate*scale, ci_low=low*scale, ci_high=high*scale,
                             mean_gross_gap=gap.mean(), mean_abs_gross_gap=gap.abs().mean()))
    return pd.DataFrame(rows)


def decision(overview, tests):
    net = overview.set_index("model").total_net
    primary = tests.loc[tests.block_sessions.eq(10)]

    def clears(model, benchmarks):
        lower = primary[primary.candidate.eq(model)].set_index("base").period_ci_low.reindex(benchmarks)
        if not np.isfinite(lower).all():
            raise ValueError("Missing required paired comparisons")
        return bool(lower.gt(0).all())

    support = {m: clears(m, PRIMARY) and bool(net[m] > 0.) for m in ARMS}
    return {"supported": support, "hybrid_superior": clears("H", ["A", "B"])}


def _controls(model, stocks, controls, days, cfg):
    """Normalize the annualized v10 and period v11 path summaries to period units."""
    schedule, picker = ARMS[model]
    random = stocks["random"]
    independent = random[random.schedule.eq(schedule)].rename(columns={
        picker + "_fraction_beaten": "fraction_beaten",
        picker + "_fraction_beaten_per_gross": "fraction_beaten_per_gross"})
    perm = stocks["persistence"]
    shuffled = perm[perm.schedule.eq(schedule) & perm.variant.eq(picker)].rename(
        columns={"mean_exposure": "mean_gross_exposure"})
    stock = pd.concat([independent.assign(variant="stock_random"),
                       shuffled.assign(variant="stock_permutation")], ignore_index=True)
    values = ["mean_net", "p025_net", "median_net", "p975_net"]
    stock[values] *= days / cfg["portfolio"]["annualization"]
    columns = ["variant", "cost_bps", "borrow_rate", "paths", *values, "mean_gross_exposure",
               "fraction_beaten", "fraction_beaten_per_gross"]
    sector = controls.assign(variant="sector_" + controls.variant)
    all_paths = pd.concat([stock[columns], sector[columns]], ignore_index=True)
    return v10._baseline(all_paths, cfg).assign(model=model)


def _summaries(daily, attribution, cfg):
    actual = daily[daily.variant.eq("model")]
    perf = accounting.performance(actual, cfg)
    main = v10._baseline(perf[perf.fold.eq("pooled")], cfg).copy()
    main["period_gross"] = main.annualized_gross * main.days / cfg["portfolio"]["annualization"]
    for label, excluded in (("energy", "Energy"), ("health", "Health Care")):
        keep = ~attribution.sector.isin([excluded, "Semiconductors"])
        remainder = attribution[keep].groupby("model").period_net.sum()
        main["period_ex_" + label + "_semis"] = main.model.map(remainder).fillna(0.)
    # Mean random paths have valid period P&L and gross but no investable Sharpe.
    stressed = accounting.charge_costs(daily, 5, cfg["screen"]["borrow_rate"])
    stats = daily.assign(stress=stressed.net_return).groupby(["model", "variant"], as_index=False).agg(
        total_net=("net_return", "sum"), period_net_5bp=("stress", "sum"),
        period_gross=("gross_return", "sum"), mean_gross_exposure=("gross_exposure", "mean"))
    active = stats[stats.variant.eq("model")].set_index("model")
    main["period_net_5bp"] = main.model.map(active.period_net_5bp)
    return main, stats[stats.variant.ne("model")].copy()


def run(panel, paths, prices, sessions, full_calendar, pairs, start, folder, cfg, names):
    """Score one fixed roster. Use warmup only to build lagged sector signals."""
    folder = Path(folder)
    full = _check_calendar(full_calendar, sessions)
    start = pd.Timestamp(start)
    calendar = full[full.trade_date.ge(start)].reset_index(drop=True)
    if (full.fold.nunique() != 1 or len(full) - len(calendar) < WINDOWS["main"]
            or len(calendar) <= 20 or calendar.trade_date.iloc[0] != start):
        raise ValueError("Need one fold, 20 prior sessions and more than 20 scored sessions")
    # No absent sector, stock or trading day may silently change an arm.
    v10.signals(panel, prices, sessions, full, names)
    hybrid = hybrid_pairs(pairs)
    if not np.array_equal(hybrid.forecast_date.unique(), full.trade_date.iloc[:-4]):
        raise ValueError("Missing or unexpected candidate dates")
    market = (panel, paths, prices, sessions, full)
    dates = {"start": start, "end": calendar.trade_date.iloc[-1],
             "days": len(calendar), "entries": len(calendar) - 4}
    spec = {"studies": {"joint": dates}, "windows": WINDOWS, "random": SECTOR_DRAWS}

    def scored(frame):
        return frame[frame.forecast_date.ge(start)].reset_index(drop=True)

    stock_checks, stocks = v10.run(scored(panel), scored(paths), prices, sessions, calendar, cfg,
                                  scored(pairs), STOCK_DRAWS, folder, names=names)
    checks = {"stock": stock_checks, "sector": {}}
    books, controls, attribution = [], [], []
    for model, (schedule, picker) in ARMS.items():
        stored = pd.read_parquet(folder / f"{schedule}_daily.parquet")
        reference = stored[stored.variant.eq(picker)].assign(model=model)
        inventory = hybrid if model == "H" else pairs
        audit, tables = v11.study_model(model, inventory, reference, market, spec, cfg, "joint", folder)
        checks["sector"][model] = audit
        sector = tables["daily"]
        labels = {v: "sector_" + v for v in sector.variant.unique() if v not in ("model", "all")}
        books.append(sector.assign(variant=sector.variant.replace(labels), model=model))
        stock_labels = {"random": "stock_random", "permutation_" + picker: "stock_permutation",
                        "momentum": "stock_momentum", "reversal": "stock_reversal"}
        stock = stored[stored.variant.isin(stock_labels)]
        books.append(stock.assign(variant=stock.variant.map(stock_labels), model=model))
        controls.append(_controls(model, stocks, tables["controls"], len(calendar), cfg))
        sectors_used = tables["sectors"].loc[tables["sectors"].variant.eq("model")]
        attribution.append(sectors_used.assign(model=model))

    daily = pd.concat(books, ignore_index=True)
    daily.to_parquet(folder / "daily.parquet", index=False)
    # Hybrid and B share all underlying pairs, so non-shuffled sector controls
    # must coincide. Hybrid and A share all independent stock control schedules.
    for other, variants in (("B", ("all", "sector_profit", "sector_random", "sector_momentum",
                                   "sector_reversal", "sector_profit5", "sector_momentum5", "sector_reversal5")),
                            ("A", ("stock_random", "stock_momentum", "stock_reversal"))):
        for variant in variants:
            rows = daily[daily.variant.eq(variant)]
            v11.check_daily(rows[rows.model.eq("H")], rows[rows.model.eq(other)])
    control = pd.concat(controls, ignore_index=True)
    sector = pd.concat(attribution, ignore_index=True)
    overview, benchmarks = _summaries(daily, sector, cfg)
    tests = comparisons(daily, cfg)
    compare = control.merge(benchmarks, on=["model", "variant"], how="inner", validate="one_to_one")
    if len(compare) != 4 * len(ARMS):
        raise ValueError("Incomplete random control diagnostics")
    np.testing.assert_allclose(compare.mean_net, compare.total_net, atol=1e-12, rtol=0.)
    checks.update(decision(overview, tests))
    return checks, dict(overview=overview, comparisons=tests, benchmarks=benchmarks,
                        sectors=sector, controls=control)
