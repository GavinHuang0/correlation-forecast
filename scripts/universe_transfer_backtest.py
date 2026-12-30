"""Holdout portfolios on fixed, dated memberships for the expanded universe."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_experiment as accounting
from scripts import sector_selection_experiment as v5
from scripts import stock_benchmark_experiment as v9
from scripts import stock_benchmark_inference as inference
from scripts import stock_benchmark_rules as rules
from scripts.continuous_spread_execution import HOLDING_SESSIONS, _check_calendar
from scripts.stock_benchmark_random import _quotes


SLOT = rules.SLOT
GROUP = rules.GROUP


def signals(panel, prices, sessions, days, names, skipped=()):
    """Compute v9's primary spread score from five completed sessions only."""
    columns = SLOT + ["stock", "asof_session", "rolling_beta"]
    u = panel[columns].sort_values(GROUP + ["stock"], ignore_index=True)
    if (u.empty or u.isna().any().any() or u.duplicated(["forecast_date", "stock"]).any()
            or not np.isfinite(u.rolling_beta.to_numpy(float)).all()):
        raise ValueError("Missing or duplicate stock-date, or invalid beta")
    expected = days.iloc[:len(days) - HOLDING_SESSIONS + 1]
    omitted = pd.to_datetime(list(skipped))
    if not omitted.is_unique or not omitted.isin(expected.trade_date).all():
        raise ValueError("Invalid cancelled entry date")
    expected = expected[~expected.trade_date.isin(omitted)]
    if (days.fold.nunique() != 1 or set(days.fold) != set(u.fold)
            or not np.array_equal(u.forecast_date.unique(), expected.trade_date)
            or u.sector.nunique() != 5 or u.benchmark.nunique() != 5
            or not u.groupby("sector").benchmark.nunique().eq(1).all()
            or not u.groupby("sector").stock.nunique().eq(names).all()
            or not u.groupby("forecast_date").sector.nunique().eq(5).all()
            or not u.groupby(GROUP).size().eq(names).all()
            or u.stock.isin(u.benchmark).any()):
        raise ValueError("Every entry date must include the complete, fixed sector universe")
    current = sessions.get_indexer(u.forecast_date)
    if (current < 5).any() or not np.array_equal(sessions.take(current - 1), u.asof_session):
        raise ValueError("Invalid information cutoff or insufficient history")
    marks = prices.pivot(index="trade_date", columns="symbol", values=["open", "close"]).reindex(sessions)

    def trailing(symbol):
        index = marks["open"].columns.get_indexer(symbol)
        first = marks["open"].to_numpy(float)[current - 5, index]
        last = marks["close"].to_numpy(float)[current - 1, index]
        if (index < 0).any() or any((x <= 0).any() or not np.isfinite(x).all() for x in (first, last)):
            raise ValueError("Missing or invalid prior price")
        return last / first - 1

    return u.assign(recent_spread=trailing(u.stock) - u.rolling_beta * trailing(u.benchmark))


def simple_pairs(universe):
    """Alphabetical tie-breaking on the already sorted universe, as in v9."""
    by = universe.groupby(GROUP).recent_spread
    long = universe.loc[by.idxmax()].reset_index(drop=True)
    short = universe.loc[by.idxmin()].reset_index(drop=True)
    if long.stock.eq(short.stock).any():
        raise ValueError("No cross-sectional signal in a sector")
    momentum = long[SLOT].assign(long=long.stock, short=short.stock)
    return {"momentum": momentum, "reversal": momentum.assign(long=momentum.short, short=momentum.long)}


def _slots(code, names):
    long, short = np.divmod(code, names - 1)
    return long, short + (short >= long)


def draw(universe, settings, names, template=None):
    """Draw on all sector-dates first, so shared slots match across schedules."""
    count = settings["paths"]
    if count < 1 or names < 2:
        raise ValueError("Need positive simulations and at least two names")
    rng = np.random.default_rng(settings["seed"])
    slots = universe.iloc[::names][SLOT].reset_index(drop=True)
    if template is None:
        code = rng.integers(names * (names - 1), size=(len(slots), count))
        return _slots(code, names)
    # One permutation of all names per sector and path for the entire evaluation.
    mapping = slots.merge(template[SLOT + ["long", "short"]], how="left", on=SLOT, validate="one_to_one")
    symbols = universe.stock.to_numpy().reshape(-1, names)
    sector, sectors = pd.factorize(slots.sector, sort=True)
    shape = (len(sectors), count, names)
    permuted = rng.permuted(np.broadcast_to(np.arange(names), shape), axis=2)

    def relabel(leg):
        match = symbols == mapping[leg].to_numpy()[:, None]
        if not match.any(axis=1).all():
            raise ValueError("Unknown stock in permutation template")
        return permuted[sector, :, match.argmax(axis=1)]

    long, short = relabel("long"), relabel("short")
    if (long == short).any():
        raise ValueError("Permutation template requires distinct stocks")
    return long, short


def simulate(universe, schedule, draws, prices, sessions, days, cfg, names):
    """Simulate fixed-share positions with overlapping holdings, one book per draw."""
    slots = universe.iloc[::names][SLOT]
    chosen = schedule.sort_values(["forecast_date", "sector"], ignore_index=True)
    index = pd.MultiIndex.from_frame(slots).get_indexer(pd.MultiIndex.from_frame(chosen[SLOT]))
    if (index < 0).any() or chosen.duplicated(GROUP).any():
        raise ValueError("Schedule differs from the eligible universe")
    symbols = universe.stock.to_numpy().reshape(-1, names)[index]
    beta = universe.rolling_beta.to_numpy(float).reshape(-1, names)[index]
    long, short = (side[index] for side in draws)
    rows = np.arange(len(chosen))[:, None]
    hedge = beta[rows, short] - beta[rows, long]
    weight = chosen.budget.to_numpy(float)[:, None] / (2 + np.abs(hedge))
    example = chosen.assign(long=symbols[rows[:, 0], long[:, 0]], short=symbols[rows[:, 0], short[:, 0]],
                            hedge=hedge[:, 0], entry_weight=weight[:, 0])
    quotes, assets, etf, nstocks, offsets = _quotes(chosen, symbols, prices, days)
    opens, closes = quotes
    left, right = assets[rows, long], assets[rows, short]
    count = long.shape[1]
    path = np.arange(count)
    cohort = np.zeros((HOLDING_SESSIONS, opens.shape[1], count))
    elapsed = np.diff(sessions.to_numpy(dtype="datetime64[D]")).astype(int)
    nights = np.r_[elapsed, 0][sessions.get_indexer(days.trade_date)]
    fields = ("gross_exposure", "max_abs_weight", "turnover", "short_dollar_days",
              "intraday_return", "overnight_return", "etf_turnover")
    result = {key: np.zeros((len(days), count)) for key in fields}
    # Expand the chosen shares at entry. Keep the other four cohorts unchanged.
    for i, (op, cl) in enumerate(zip(opens, closes)):
        prior = cohort.sum(axis=0)
        entry = cohort[i % HOLDING_SESSIONS]
        exit_shares = cohort[(i + 1) % HOLDING_SESSIONS]
        part = slice(offsets[i], offsets[i + 1])
        np.add.at(entry, (left[part], path), weight[part] / op[left[part]])
        np.add.at(entry, (right[part], path), -weight[part] / op[right[part]])
        np.add.at(entry, etf[part], weight[part] * hedge[part] / op[etf[part], None])
        held = prior + entry
        exposure = np.abs(held) * op[:, None]
        traded = np.abs(entry) * op[:, None] + np.abs(exit_shares) * cl[:, None]
        result["gross_exposure"][i] = exposure.sum(axis=0)
        result["max_abs_weight"][i] = exposure.max(axis=0)
        result["turnover"][i] = traded.sum(axis=0)
        result["etf_turnover"][i] = traded[nstocks:].sum(axis=0)
        result["intraday_return"][i] = (held * (cl - op)[:, None]).sum(axis=0)
        if i:
            result["overnight_return"][i] = (prior * (op - closes[i - 1])[:, None]).sum(axis=0)
        shorts = np.maximum(exit_shares - held, 0.) * cl[:, None]
        result["short_dollar_days"][i] = shorts.sum(axis=0) * nights[i]
        exit_shares.fill(0.)
    result["gross_return"] = result["intraday_return"] + result["overnight_return"]
    result["trading_cost"] = result["turnover"] * cfg["screen"]["cost_bps_per_side"] / 10000
    result["borrow_cost"] = result["short_dollar_days"] * cfg["screen"]["borrow_rate"] / 365
    result["net_return"] = result["gross_return"] - result["trading_cost"] - result["borrow_cost"]
    return example, {k: v.T for k, v in result.items()}


def distribution(sim, books, cfg):
    """Compare each priced path to each observed strategy at the same cost assumptions."""
    annual = cfg["portfolio"]["annualization"]
    raw = sim["gross_return"].mean(axis=1) * annual
    turnover = sim["turnover"].mean(axis=1) * annual
    short = sim["short_dollar_days"].mean(axis=1) * annual / 365
    exposure = sim["gross_exposure"].mean(axis=1)
    if not (exposure > 0).all():
        raise ValueError("No realized gross in a simulated book")
    rows = []
    for rate in cfg["portfolio"]["borrow_grid"]:
        for side in cfg["portfolio"]["cost_grid_bps"]:
            net = raw - side * turnover / 10000 - rate * short
            daily = sim["gross_return"] - side * sim["turnover"] / 10000 - rate * sim["short_dollar_days"] / 365
            low, median, high = np.quantile(net, [.025, .5, .975])
            row = dict(paths=len(net), cost_bps=side, borrow_rate=rate, mean_gross=raw.mean(),
                       mean_net=net.mean(), p025_net=low, median_net=median, p975_net=high,
                       mean_turnover=turnover.mean(), mean_gross_exposure=exposure.mean(),
                       mean_path_volatility=daily.std(axis=1, ddof=1).mean() * np.sqrt(annual))
            for picker, book in books.items():
                observed = accounting.charge_costs(book, side, rate).net_return.mean() * annual
                gross = book.gross_exposure.mean()
                row[picker + "_fraction_beaten"] = (observed > net).mean()
                row[picker + "_fraction_beaten_per_gross"] = (observed / gross > net / exposure).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def _baseline(frame, cfg):
    s = cfg["screen"]
    return frame.loc[frame.cost_bps.eq(s["cost_bps_per_side"]) & frame.borrow_rate.eq(s["borrow_rate"])]


def _test(books, cfg):
    """Condition paired comparisons on the daily average of individually priced paths."""
    def contrasts(random):
        rows = [books[k].assign(variant=k) for k in ("A", "B", "momentum", "reversal")]
        rows.append(random.assign(variant="random"))
        return inference.comparisons(pd.concat(rows, ignore_index=True), cfg)

    tests = [contrasts(books["random"])]
    for model in "AB":
        alt = contrasts(books["permutation_" + model])
        tests.append(alt[alt.candidate.eq(model) & alt.base.eq("random")].assign(base="permutation"))
    return pd.concat(tests, ignore_index=True)


def _study(schedule, universe, choices, draws, panel, paths, prices, sessions, days, cfg, names, labels):
    books, trades, sectors = {}, {}, []
    annual = cfg["portfolio"]["annualization"]
    for picker, selected in choices.items():
        trades[picker] = rules.size(schedule, selected, universe)
        book, pos = v9.execute(trades[picker], panel, paths, prices, sessions, days, cfg)
        books[picker] = book
        attribution = v5.sector_stats(trades[picker], pos, labels, days, cfg)
        np.testing.assert_allclose(attribution.net_return.sum(), book.net_return.mean() * annual,
                                   atol=1e-12, rtol=0.)
        sectors.append(attribution.assign(variant=picker))
    v9.verify_opposites(books["reversal"], books["momentum"])
    deterministic = pd.concat([v.assign(variant=k) for k, v in books.items()], ignore_index=True)
    portfolio = accounting.performance(deterministic.assign(model="holdout"), cfg).drop(columns="model")
    pooled = _baseline(portfolio[portfolio.fold.eq("pooled")], cfg)
    if len(pooled) != len(books):
        raise ValueError("Missing baseline cost configuration")
    overview = pooled.assign(net_per_mean_gross=pooled.annualized_net / pooled.mean_gross_exposure)
    checks = {"entries": len(schedule)}
    means, persistence = {}, []
    for picker, selected in draws.items():
        sample, simulations = simulate(universe, schedule, selected, prices, sessions, days, cfg, names)
        replay, _ = v9.execute(sample, panel, paths, prices, sessions, days, cfg)
        error = max(float(np.abs(replay[k].to_numpy() - v[0]).max()) for k, v in simulations.items())
        if not np.isfinite(error) or error > 1e-12:
            raise ValueError("Simulation differs from independent execution")
        checks[f"max_{picker}_replay_error"] = error
        means[picker] = days.assign(**{k: v.mean(axis=0) for k, v in simulations.items()})
        if picker == "random":
            independent = distribution(simulations, books, cfg)
        else:
            m = picker[-1]
            base = _baseline(distribution(simulations, {m: books[m]}, cfg), cfg)
            row = base.rename(columns={"mean_gross_exposure": "mean_exposure",
                                       m + "_fraction_beaten": "fraction_beaten",
                                       m + "_fraction_beaten_per_gross": "fraction_beaten_per_gross"})
            persistence.append(row.assign(variant=m, model_net=books[m].net_return.mean() * annual,
                                          model_exposure=books[m].gross_exposure.mean()))
    books.update(means)
    daily = pd.concat([v.assign(variant=k) for k, v in books.items()], ignore_index=True)
    orders = pd.concat([v.assign(variant=k) for k, v in trades.items()], ignore_index=True)
    tables = dict(overview=overview, portfolio=portfolio, comparisons=_test(books, cfg), random=independent,
                  persistence=pd.concat(persistence), sectors=pd.concat(sectors), overlap=v9.overlap(trades))
    return checks, tables, orders, daily


def run(panel, paths, prices, sessions, calendar, cfg, pairs, settings, folder, unit=.02, names=10,
        skipped=()):
    """Evaluate the two native schedules, both crossovers, and the all-sector benchmark."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    days = _check_calendar(calendar, sessions)
    universe = signals(panel, prices, sessions, days, names, skipped)
    labels = pd.concat([universe[[col, "sector"]].rename(columns={col: "symbol"})
                        for col in ("stock", "benchmark")]).drop_duplicates().set_index("symbol").sector
    if not labels.index.is_unique:
        raise ValueError("Sector attribution requires disjoint symbols")
    schedules = rules.schedules(pairs, unit)
    pd.testing.assert_frame_equal(schedules["all"][SLOT].reset_index(drop=True),
                                  universe.iloc[::names][SLOT].reset_index(drop=True), check_dtype=False)
    choices = {m: pairs.loc[pairs.model.eq(m), SLOT + ["long", "short"]] for m in "AB"}
    choices.update(simple_pairs(universe))
    draws = {"random": draw(universe, settings, names)}
    for m in "AB":
        draws["permutation_" + m] = draw(universe, settings, names, choices[m])
    universe.to_parquet(folder / "signals.parquet", index=False)
    checks, tables = {}, {}
    for key, schedule in schedules.items():
        checks[key], frames, orders, daily = _study(
            schedule, universe, choices, draws, panel, paths, prices, sessions, days, cfg, names, labels
        )
        orders.to_parquet(folder / f"{key}_orders.parquet", index=False)
        daily.to_parquet(folder / f"{key}_daily.parquet", index=False)
        for name, table in frames.items():
            tables.setdefault(name, []).append(table.assign(schedule=key))
    return checks, {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
