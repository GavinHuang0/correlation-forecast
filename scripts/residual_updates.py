"""Daily corrections from mature residuals of the protected research forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import protected_calibration as protected
from scripts.forecast_transfer import INDEX, OUT, ROOT, common, csv

RESULTS = ROOT / "residuals/updates"
OUTPUT = OUT / "residuals/updates"
METHODS = ["upd_hier", "upd_market", "upd_sector", "upd_fast", "upd_stale",
           "upd_reversal", "upd_reverse_local", "upd_reverse_stale"]
BASELINES = {"t1_etf": "extended_recent126", "t2_etf": "extended_both_recent",
             "t1_loo": "anchor_joint", "t2_loo": "anchor_joint"}
BURN = 63
DELAY = 20
SHRINK = (.35, .25, .15)


def levels(sums, masses, sector):
    """Partially pool stock estimates, giving each eligible stock-origin a common date weight."""
    if not np.isfinite(sums).all() or (masses < 0).any() or masses.sum() <= 0:
        raise ValueError("Invalid weighted history")
    market = sums.sum() / masses.sum()
    sec_mass = np.bincount(sector, weights=masses)
    sec_sum = np.bincount(sector, weights=sums)
    sectors = np.divide(sec_sum, sec_mass, out=np.full_like(sec_sum, market), where=sec_mass > 0)
    sector_mean = sectors[sector]
    stocks = np.divide(sums, masses, out=sector_mean.copy(), where=masses > 0)
    first = np.full_like(stocks, SHRINK[0] * market)
    second = first + SHRINK[1] * (sector_mean - market)
    third = second + SHRINK[2] * (stocks - sector_mean)
    return first, second, third


def corrections(starts, ends, error, eligible, sector, half_life=63, delay=0, burn=BURN):
    """Use outcomes with end session strictly before start minus any extra delay."""
    if (np.any(np.diff(starts) <= 0) or np.any(np.diff(ends) <= 0)
            or len(ends) != len(starts) or (starts > ends).any()
            or error.shape != (len(starts), len(sector)) or eligible.shape != error.shape
            or eligible.dtype != bool or half_life <= 0 or delay < 0 or burn < 1):
        raise ValueError("Invalid observations or chronology")
    count = np.searchsorted(ends, starts-delay, side="left")
    result = np.zeros((3, *error.shape))
    for i, stop in enumerate(count):
        if stop < burn:
            continue
        if ends[stop-1] >= starts[i] - delay:
            raise ValueError("Immature response")
        # Only completed outcomes are sliced. Each prior origin can contribute at
        # most once, even if two five-session targets overlap.
        weight = np.exp2((ends[:stop]-ends[stop-1]) / half_life)
        selected = eligible[:stop]
        total = weight @ np.where(selected, error[:stop], 0.)
        masses = weight @ selected
        if masses.sum() > 0:
            result[:, i, :] = levels(total, masses, sector)
    return np.where(eligible[None, :, :], result, 0.), count


def reversal(starts, ends, error, eligible, sector, delay=0, burn=BURN):
    """Explore persistence in market bias and reversal in the deviations from it."""
    needed = starts-1-delay
    stop = np.searchsorted(ends, needed, side="right")
    live = (stop >= burn) & (ends[np.maximum(stop-1, 0)] == needed)
    dates = stop[live]-1
    # The historical bias is forecast minus realized. Use the complete, already
    # observed cross-section here, including past earnings rows.
    bias = -error[dates]
    common_bias = bias.mean(axis=1, keepdims=True)
    sector_bias = np.empty_like(bias)
    for s in np.unique(sector):
        members = sector == s
        sector_bias[:, members] = bias[:, members].mean(axis=1, keepdims=True)
    sector_part = sector_bias - common_bias
    stock_part = bias - sector_bias
    local = .10 * (sector_part + stock_part)
    out = np.zeros((2, *error.shape))
    out[0, live] = local - .10 * common_bias
    out[1, live] = local
    return np.where(eligible[None, :, :], out, 0.), live


def estimates(p, target, sessions):
    """Return the forecast panel, and the latest label used at each origin."""
    horizon = protected.cal.HORIZONS[target]
    if (len(p) == 0 or not p.target.eq(target).all() or p.duplicated(["stock","forecast_date"]).any()
            or not p.forecast_date.is_monotonic_increasing
            or not p.groupby("forecast_date").size().eq(30).all() or p.extended.dtype != bool
            or p.forecast_date.min() < pd.Timestamp("2024-01-01")
            or p.end_date.max() > pd.Timestamp("2026-06-30")):
        raise ValueError("Unexpected prediction panel")
    for key in ("stock", "sector"):
        ids = p[key].to_numpy().reshape(-1, 30)
        if not np.all(ids == ids[:1]):
            raise ValueError("Inconsistent panel ordering or sector assignment")
    sector, _ = pd.factorize(p.sector.iloc[:30])
    if not np.array_equal(np.bincount(sector), np.full(5, 6)):
        raise ValueError("Expected five sectors of six stocks")
    starts = sessions.get_indexer(p.forecast_date.iloc[::30])
    ends = sessions.get_indexer(p.end_date.iloc[::30])
    if ((starts < 0).any() or (ends < 0).any() or not np.all(ends-starts == horizon-1)
            or not p.groupby("forecast_date").end_date.nunique().eq(1).all()):
        raise ValueError("Unrecognized forecast horizon or calendar")
    base = p[BASELINES[target]].to_numpy()
    error = (p.actual_fisher_z.to_numpy()-base).reshape(-1, 30)
    if not np.isfinite(error).all():
        raise ValueError("Missing baseline or label")
    eligible = (~p.extended).to_numpy().reshape(-1, 30)
    args = (starts, ends, error, eligible, sector)
    (market, sectors, hier), count = corrections(*args)
    fast = corrections(*args, half_life=21)[0][2]
    stale, delayed = corrections(*args, delay=DELAY)
    (reverse, local), exact = reversal(*args)
    (old_reverse, _), old_exact = reversal(*args, delay=DELAY)
    out = p[INDEX].copy()
    out["baseline"] = base
    deltas = (hier, market, sectors, fast, stale[2], reverse, local, old_reverse)
    for name, delta in zip(METHODS, deltas, strict=True):
        out[name] = base + delta.ravel()
        np.testing.assert_array_equal(out.loc[p.extended, name], base[p.extended])
    history = pd.DataFrame(dict(target=target, forecast_date=sessions[starts],
                                eligible=eligible.sum(1), mature=count, delayed_mature=delayed,
                                exact=exact, delayed_exact=old_exact))
    for name, n in [("latest", count), ("delayed_latest", delayed)]:
        history[name] = pd.Series(sessions[ends[np.maximum(n-1, 0)]]).where(n >= BURN)
    return out, history


def summarize(p, out, history):
    """Compare to the original forecasts and pair live/stale after both burn-in periods."""
    rows = []
    z = p.actual_fisher_z.to_numpy()[:, None]
    loss = (out[["baseline", *METHODS]].to_numpy()-z)**2
    common_dates = history.delayed_mature.to_numpy() >= BURN
    exact = (history.exact & history.delayed_exact).to_numpy()
    for group, mask in [("all", np.ones(len(p), bool)), ("eligible", ~p.extended.to_numpy()),
                        ("common", np.repeat(common_dates, 30)), ("common_exact", np.repeat(exact, 30))]:
        sums = loss[mask].sum(0)
        for i, name in enumerate(METHODS, 1):
            control = "upd_reverse_stale" if name.startswith("upd_revers") else "upd_stale"
            rows.append(dict(target=p.target.iloc[0], sample=group, model=name, rows=mask.sum(),
                             gain=100*(1-sums[i]/sums[0]), control=control,
                             vs_stale=100*(1-sums[i]/sums[METHODS.index(control)+1])))
    return rows


def main():
    sessions = protected.cal.cal.sessions()
    hashes = common.load_json(protected.RESULTS / "audit.json")["output_sha256"]
    paths, audit, stats = {}, [], []
    for target, base in BASELINES.items():
        path = protected.OUTPUT / f"{target}.parquet"
        if common.sha256_file(path) != hashes[path.as_posix()]:
            raise ValueError(f"Changed predictions for {target}")
        p = pd.read_parquet(path, columns=[*INDEX, "target", "extended", base, "end_date", "actual_fisher_z"])
        out, history = estimates(p, target, sessions)
        result = OUTPUT / f"{target}.parquet"
        common.atomic_parquet(result, out)
        paths[result.as_posix()] = common.sha256_file(result)
        audit.append(history)
        stats.extend(summarize(p, out, history))
    csv(RESULTS / "history.csv", pd.concat(audit, ignore_index=True))
    csv(RESULTS / "checks.csv", stats)
    common.atomic_json(RESULTS / "audit.json", dict(input_sha256=hashes, output_sha256=paths,
        calendar_sha256=common.sha256_file(protected.cal.cal.CAL), shrink=SHRINK, baselines=BASELINES,
        burn_in=BURN, half_lives=[63, 21], control_delay=DELAY))
    print(pd.DataFrame(stats).query("sample=='all'").pivot(index="model", columns="target", values="gain"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
