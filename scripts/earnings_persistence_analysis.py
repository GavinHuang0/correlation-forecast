"""Paired forecast comparisons and separate retrospective event-time diagnostics."""
from __future__ import annotations

from functools import lru_cache
import numpy as np
import pandas as pd

from scripts.earnings_persistence import BASES, WIDTHS, cal, ex, pairs, write


@lru_cache(maxsize=8)
def weights(sizes, block=10):
    if block == 10:
        return ex.bootstrap_weights(sizes)
    rng = np.random.default_rng(1729)
    result = np.zeros((2000, sum(sizes)))
    for row in result:
        offset = 0
        for n in sizes:
            picked = ex.run_final_comparison.moving_block_positions(n, block_sessions=block, rng=rng)
            row[offset:offset+n] = np.bincount(picked, minlength=n)
            offset += n
    return result


def simultaneous(point, draws):
    """Approximate simultaneous intervals over the columns, with centered bootstrap deviations."""
    error = draws.std(axis=0, ddof=1)
    if (error <= 0).any() or not np.isfinite(draws).all():
        raise ValueError("Degenerate bootstrap")
    critical = np.quantile(np.max(np.abs((draws - draws.mean(axis=0)) / error), axis=1), .95)
    return point - critical * error, point + critical * error


def window_name(base, width, notices):
    return f"{base}_notices{width}" if notices else f"{base}_w{width:02}"


def window_scores(group, base, notices=False):
    names = [base] + [window_name(base, k, notices) for k in WIDTHS]
    loss = group[names].sub(group.actual_fisher_z, axis=0).pow(2)
    daily = loss.groupby([group.fold, group.forecast_date]).sum()
    sizes = tuple(daily.groupby(level=0).size())
    def gains(values):
        return 100 * (1 - values[..., 1:] / values[..., :1])
    point = gains(daily.sum().to_numpy())
    draws = gains(weights(sizes) @ daily.to_numpy())
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    low, high = simultaneous(point, draws)
    long_lo, long_hi = np.quantile(gains(weights(sizes, 20) @ daily.to_numpy()), [.025, .975], axis=0)
    won = (gains(daily.groupby(level=0).sum().to_numpy()) > 0).sum(axis=0)
    return pd.DataFrame(dict(target=group.target.iloc[0], reference=base, sessions=WIDTHS,
                             signal="notices" if notices else "combined",
                             mse_gain_pct=point, lo_pct=lo, hi_pct=hi, folds_won=won,
                             simultaneous_lo=low, simultaneous_hi=high,
                             block20_lo=long_lo, block20_hi=long_hi))


def select_past(group, base="fixed", notices=False):
    """Only earlier test folds may choose a width, including the no-window option."""
    names = [base] + [window_name(base, k, notices) for k in WIDTHS]
    choices, frames = [], []
    for fold in sorted(group.fold.unique())[1:]:
        past = group[group.fold.lt(fold)]
        selected = past[names].sub(past.actual_fisher_z, axis=0).pow(2).sum().idxmin()
        test = group[group.fold.eq(fold)].copy()
        test["selected"] = test[selected]
        frames.append(test)
        choices.append(dict(target=test.target.iloc[0], fold=fold, reference=base,
                            signal="notices" if notices else "combined",
                            selected=selected, prior_rows=len(past)))
    return choices, pd.concat(frames, ignore_index=True)


def event_clock(group, sessions, events):
    """Realized reaction dates are confined to retrospective measurement."""
    dates = sessions.get_indexer(group.forecast_date)
    age = np.full(len(group), np.inf)
    lead = np.full(len(group), np.inf)
    for stock in group.stock.unique():
        ix = np.flatnonzero(group.stock.eq(stock))
        observed = np.sort(sessions.get_indexer(events.loc[events.stock.eq(stock), "reaction_date"]))
        if not len(observed) or (observed < 0).any():
            raise ValueError("Invalid reaction day")
        offset = observed.searchsorted(dates[ix], side="right")
        has_last, has_next = offset > 0, offset < len(observed)
        age[ix[has_last]] = dates[ix[has_last]] - observed[offset[has_last] - 1]
        lead[ix[has_next]] = observed[offset[has_next]] - dates[ix[has_next]]
    return age, lead


def peer_gap(group, values, eligible):
    """Subtract the same-session, same-sector mean, excluding the focal stock."""
    controls = values.where(eligible)
    peers = controls.groupby([group.forecast_date, group.sector])
    count = peers.transform("count") - eligible.astype(int)
    total = peers.transform("sum") - controls.fillna(0)
    return values - total / count.where(count.gt(0))


def profile(group, sessions, events):
    group = group.reset_index(drop=True)
    age, lead = event_clock(group, sessions, events)
    # The same exclusion rule across horizons avoids upcoming earnings in controls.
    eligible = (age > 2) & (lead > 4)
    raw = group.actual_correlation
    bias = group.fixed - group.actual_fisher_z
    metrics = {"realized": raw, "bias": bias,
               "peer_bias_gap": peer_gap(group, bias, eligible),
               "peer_corr_gap": peer_gap(group, raw, eligible)}
    # Include all forecast dates in the bootstrap, even those with no reports at a particular age.
    days = group.groupby(["fold", "forecast_date"], sort=True)
    day = days.ngroup().to_numpy()
    sizes = tuple(group.groupby("fold").forecast_date.nunique())
    block = weights(sizes)
    cells = [(i, i) for i in range(31)] + [(1, 2), (3, 5), (6, 10), (11, 15), (16, 20),
                                                (21, 30), (31, 45), (3, 20)]
    # Only reaction sessions inside this test period, including incomplete tails.
    current = (sessions.get_indexer(group.forecast_date) - age) >= sessions.searchsorted("2024-01-01")
    masks = np.stack([(age >= left) & (age <= right) & current & (lead > 4)
                      for left, right in cells], axis=1)
    result = pd.DataFrame(dict(target=group.target.iloc[0], start=[a for a, _ in cells],
                               end=[b for _, b in cells], rows=masks.sum(axis=0)))
    for name, metric in metrics.items():
        valid = masks & metric.notna().to_numpy()[:, None]
        values = metric.fillna(0).to_numpy()[:, None] * valid
        sums, counts = np.zeros((sum(sizes), len(cells))), np.zeros((sum(sizes), len(cells)))
        np.add.at(sums, day, values)
        np.add.at(counts, day, valid)
        obs = sums.sum(axis=0) / counts.sum(axis=0)
        draws = (block @ sums) / (block @ counts)
        result[name] = obs
        result[name + "_lo"], result[name + "_hi"] = np.quantile(draws, [.025, .975], axis=0)
        idx = result.start.eq(result.end) & result.start.gt(0)
        low, high = simultaneous(obs[idx], draws[:, idx])
        result.loc[idx, name + "_sim_lo"] = low
        result.loc[idx, name + "_sim_hi"] = high
        if name == "peer_bias_gap":
            result["matched_rows"] = valid.sum(axis=0)
        if name in ("bias", "realized"):
            ref = cells.index((31, 45))
            delta = draws - draws[:, [ref]]
            result[name + "_vs_late"] = obs - obs[ref]
            result[name + "_vs_late_lo"], result[name + "_vs_late_hi"] = np.quantile(
                delta, [.025, .975], axis=0)
    return result


def conditional_scores(group, notices=False):
    """Distinguish gains when signaled from changes due to refitting shared controls."""
    rows = []
    for width in WIDTHS:
        subset = (group.notice_age if notices else group.signal_age).le(width)
        for prefix in ("fixed", "level"):
            model = window_name(prefix, width, notices)
            reference = (group[prefix] - group.actual_fisher_z).pow(2)
            new = (group[model] - group.actual_fisher_z).pow(2)
            for flagged, mask in [(True, subset), (False, ~subset)]:
                rows.append(dict(target=group.target.iloc[0], model=model, reference=prefix,
                                 flagged=flagged, rows=mask.sum(),
                                 reference_mse=reference[mask].mean(), mse=new[mask].mean(),
                                 mse_gain_pct=100 * (1 - new[mask].sum() / reference[mask].sum()),
                                 contribution_pp=100 * (reference - new)[mask].sum() / reference.sum()))
    return rows


def evaluate(pred):
    scores, sectors, windows, choices, profiles = [], [], [], [], []
    sessions = cal.sessions()
    events = pd.read_csv(ex.EVENTS, usecols=["stock", "reaction_date"], parse_dates=["reaction_date"])
    conditional = []
    for _, group in pred.groupby("target"):
        conditional.extend(conditional_scores(group))
        conditional.extend(conditional_scores(group, notices=True))
        scores.extend(ex.scores(group, pairs(), "all"))
        for base in BASES:
            windows.append(window_scores(group, base))
            if base in ("fixed", "level"):
                windows.append(window_scores(group, base, notices=True))
        comparisons = [("fixed_decay_one", "fixed")]
        for base, notices in [("fixed", False), ("fixed", True), ("level", True)]:
            names = [window_name(base, k, notices) for k in WIDTHS]
            comparisons.extend([(name, base) for name in names] + [(names[1], names[0])])
            picked, later = select_past(group, base, notices)
            choices.extend(picked)
            label = "later" if not notices else f"later_notices_{base}"
            scores.extend(ex.scores(later, [("selected", col) for col in [base, *names[:2]]]
                                    + [(name, base) for name in names], label))
        sectors.extend(ex.sector_results(group, comparisons, "all"))
        profiles.append(profile(group, sessions, events))
    windows = pd.concat(windows, ignore_index=True)
    write("scores.csv", scores)
    write("sectors.csv", sectors)
    write("windows.csv", windows)
    write("selection.csv", choices)
    write("conditional.csv", conditional)
    write("profile_ex_post_only.csv", pd.concat(profiles, ignore_index=True))
    print(windows.query("reference == 'fixed'").pivot(
        index=["signal", "sessions"], columns="target", values="mse_gain_pct").round(4).to_string())
