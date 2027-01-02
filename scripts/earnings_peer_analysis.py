"""Paired date-block inference, bias attribution and diagnostics on saved forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.earnings_peer_bias import REFITS, RAW_CHECK, cal, write
from scripts.earnings_persistence_analysis import weights, simultaneous

REPORT = ["base", "stocks", "plain", "fixed", "level", "curve", "regular", "regular_d1",
          "regular_basket", "relative_common", "fisher_rth_lasso", "fisher_rth_fixed",
          "fisher_rth_level", "fisher_rth_level_d1", "fisher_rth_basket", "fisher_rth_basket_d1",
          "fisher_rth_sector", "fisher_rth_sector_d1", "fisher_rth_joint", "fisher_rth_joint_d1"]
HEAD = ["fixed", "level", "regular", "regular_basket", "fisher_rth_level", "fisher_rth_basket",
        "fisher_rth_sector", "fisher_rth_joint"]


def comparisons(families):
    """Separate exploratory searches from paired controls."""
    groups = {
        "calibration": [(m, "fixed") for m in families if m != "fixed"],
        "post_one": [(m + "_d1", m) for m in families],
        "post_two": [(m + "_d2", m) for m in families],
        "post_long": [(m + "_d30", m) for m in families],
        "placebo": [(m + "_other", m) for m in families],
        "joint": [(m + "_d1", "fixed") for m in families],
        "active": [(m, "base") for m in ["plain", "stocks", *REFITS, *families,
                                           *[n + "_d1" for n in families]]],
        "direct": [("regular", "level"), ("regular", "full_day"), ("regular", "lag21"),
                   ("regular_basket", "regular"), ("fisher_rth_level", "fisher_rth_fixed"),
                   ("fisher_rth_level", "fisher_rth_lasso"), ("fisher_rth_level", "regular"),
                   ("fisher_rth_level", "level"), ("fisher_rth_level", "rth_level"),
                   ("fisher_rth_level", "fisher_level"), ("fisher_rth_basket", "fisher_rth_level"),
                   ("fisher_rth_basket_d1", "fisher_rth_level_d1"),
                   ("fisher_rth_level_d1", "fixed_d1"), ("fisher_rth_level_d1", "level_d1"),
                   ("fisher_rth_level_d1", "regular_d1"), ("fisher_rth_level_d1", "fisher_rth_lasso"),
                   ("fisher_rth_sector", "fisher_rth_level"), ("fisher_rth_joint", "fisher_rth_sector"),
                   ("fisher_rth_joint", "fisher_rth_basket"), ("fisher_rth_joint_d1", "fisher_rth_sector_d1"),
                   ("fisher_rth_joint_d1", "fisher_rth_level_d1"), ("fisher_rth_joint_d1", "regular_d1"),
                   ("fisher_rth_joint_d1", "level_d1"), ("fisher_rth_joint_d1", "fixed_d1"),
                   ("fisher_rth_sector_d1", "fisher_rth_level_d1"), ("fisher_rth_sector_d1", "level_d1"),
                   ("fisher_rth_sector_d1", "regular_d1"), ("fisher_rth_sector_d1", "fixed_d1"),
                   *[(m + "_d1", m + s) for m in HEAD for s in ("_d2", "_other")]],
    }
    return groups


def paired(pred, errors, groups, scale):
    """Bootstrap the same whole dates for every model and both scales."""
    dates = [pred.fold, pred.forecast_date]
    daily = errors.pow(2).groupby(dates).sum()
    by_fold = daily.groupby(level=0).sum()
    sizes = tuple(daily.groupby(level=0).size())
    boot = weights(sizes)
    n = len(pred)
    draws = boot @ daily.to_numpy()
    totals = daily.sum().to_numpy()
    longer = weights(sizes, 20) @ daily.to_numpy()
    bias = boot @ errors.groupby(dates).sum().to_numpy() / n
    low, high = np.percentile(bias, [2.5, 97.5], axis=0)
    metrics = pd.DataFrame(dict(scale=scale, model=errors.columns, rows=n, dates=len(daily),
                                bias=errors.mean().values, bias_lo=low, bias_hi=high,
                                rmse=np.sqrt(totals / n), mae=errors.abs().mean().values))
    comparisons = []
    for label, pairs in groups.items():
        arms, refs = zip(*pairs)
        i, j = [daily.columns.get_indexer(cols) for cols in (arms, refs)]
        if min(i.min(), j.min()) < 0:
            raise ValueError("Missing forecast comparison")
        def gain(sums):
            return 100 * (1 - sums[..., i] / sums[..., j])
        point, samples = gain(totals), gain(draws)
        lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
        lo20, hi20 = np.percentile(gain(longer), [2.5, 97.5], axis=0)
        sim_lo, sim_hi = simultaneous(point, samples)
        fold = gain(by_fold.to_numpy())
        comparisons.append(pd.DataFrame(dict(
            scale=scale, family=label, model=arms, reference=refs, mse_gain_pct=point,
            lo_pct=lo, hi_pct=hi, simultaneous_lo=sim_lo, simultaneous_hi=sim_hi,
            block20_lo=lo20, block20_hi=hi20, folds_won=(fold > 0).sum(axis=0),
            **dict(zip(by_fold.index, fold)))))
    return metrics, pd.concat(comparisons, ignore_index=True)


def diagnostics(pred):
    """Descriptive only. Forecast levels define bins, never realized outcomes."""
    groups = [("all", "all", pred)]
    for key in ("fold", "sector", "stock", "event", "day1"):
        groups.extend((key, str(value), g) for value, g in pred.groupby(key))
    for key, sortby in [
        ("base_z", pd.cut(pred.base, [-np.inf, .5, 1, np.inf], right=False)),
        ("lag_vix", pd.cut(pred.lag_vix, [-np.inf, 15, 25, np.inf], right=False)),
        ("calendar", np.select([pred.event, pred.day1], ["event", "day1"], default="other")),
    ]:
        groups.extend((key, str(value), g) for value, g in pred.groupby(sortby, observed=True))
    groups.append(("exclude", "2025H1", pred[pred.fold.ne("fold_11")]))
    for sector in pred.sector.unique():
        groups.append(("exclude", sector, pred[pred.sector.ne(sector)]))
    # Each phase is a sequence of non-overlapping five-session targets.
    phase = cal.sessions().get_indexer(pred.forecast_date) % 5
    groups.extend(("phase", str(value), g) for value, g in pred.groupby(phase))
    rows = []
    for key, value, g in groups:
        e = g[REPORT].sub(g.actual_fisher_z, axis=0)
        raw = np.tanh(g[REPORT]).sub(g.actual_correlation, axis=0)
        loss = e.pow(2).mean()
        rows.append(pd.DataFrame(dict(
            split=key, value=value, model=REPORT, rows=len(g), dates=g.forecast_date.nunique(),
            mean_z=g.actual_fisher_z.mean(), forecast_z=g[REPORT].mean().values, z_bias=e.mean().values,
            z_rmse=np.sqrt(loss.values), raw_bias=raw.mean().values, raw_rmse=np.sqrt(raw.pow(2).mean().values),
            gain_fixed_pct=100*(1-loss.values/loss.fixed), gain_base_pct=100*(1-loss.values/loss.base),
            gain_before_post_pct=[100*(1-loss[m]/loss[m[:-3]]) if m.endswith("_d1") else np.nan
                                  for m in REPORT])))
    return pd.concat(rows, ignore_index=True)


def conditional(pred):
    """Keep zero-event dates in the bootstrap. Distinguish the signal from refit spillovers."""
    rows = []
    sizes = tuple(pred.groupby("fold").forecast_date.nunique())
    draws = weights(sizes)
    masks = {"day1": pred.day1, "off": ~pred.day1,
             "day1_alone": pred.day1 & pred.peers_reporting.eq(0),
             "day1_cluster": pred.day1 & pred.peers_reporting.gt(0)}
    for name in HEAD:
        models = [name, name + "_d1"]
        error = pred[models].sub(pred.actual_fisher_z, axis=0)
        loss = error ** 2
        for key, mask in masks.items():
            daily = loss.mul(mask, axis=0).groupby([pred.fold, pred.forecast_date]).sum()
            baseline, new = daily.sum()
            sample = draws @ daily.to_numpy()
            lo, hi = np.percentile(100*(1-sample[:, 1]/sample[:, 0]), [2.5, 97.5])
            rows.append(dict(model=models[1], reference=name, subset=key, rows=mask.sum(),
                             dates=pred.forecast_date[mask].nunique(),
                             bias_before=error[name][mask].mean(), bias_after=error[models[1]][mask].mean(),
                             mse_gain_pct=100*(1-new/baseline), lo_pct=lo, hi_pct=hi,
                             contribution_pp=100*(baseline-new)/loss[name].sum()))
    return rows


def components(pred):
    """Orthogonal squared-error components on a balanced panel, in Fisher space."""
    errors = pred[REPORT].sub(pred.actual_fisher_z, axis=0)
    avg = errors.mean()
    half = errors.groupby(pred.fold).transform("mean")
    day = errors.groupby(pred.forecast_date).transform("mean")
    group = errors.groupby([pred.forecast_date, pred.sector]).transform("mean")
    parts = {"pooled_bias": avg**2, "half_year": ((half - avg)**2).mean(),
             "day": ((day - half)**2).mean(), "sector_date": ((group - day)**2).mean(),
             "within_sector": ((errors - group)**2).mean()}
    mse = (errors**2).mean()
    np.testing.assert_allclose(sum(parts.values()), mse, atol=1e-12)
    return [dict(model=m, component=k, mse=part[m], share_pct=100*part[m]/mse[m],
                 gain_vs_fixed_pp=100*(part.fixed-part[m])/mse.fixed)
            for k, part in parts.items() for m in REPORT]


def select_past(pred, families):
    """Choose a no-post model on earlier halves. Compare both versions on the next half."""
    frames, records = [], []
    for fold in sorted(pred.fold.unique())[1:]:
        past = pred.loc[pred.fold.lt(fold)]
        this = pred.loc[pred.fold.eq(fold)]
        if not past.end_date.max() < this.forecast_date.min():
            raise ValueError("Cannot use immature labels for selection")
        mse = past[families].sub(past.actual_fisher_z, axis=0).pow(2).mean()
        best = mse.idxmin()
        part = this[["fold", "forecast_date", "actual_fisher_z", "actual_correlation", "base", "fixed"]].copy()
        part["selected"] = this[best]
        part["selected_d1"] = this[best + "_d1"]
        frames.append(part)
        records.append(dict(fold=fold, selection=best, earlier_rows=len(past),
                            last_label=past.end_date.max(), first_test=this.forecast_date.min()))
    return pd.concat(frames, ignore_index=True), records


def selection_check(pred, families):
    later, records = select_past(pred, families)
    cols = ["base", "fixed", "selected", "selected_d1"]
    pairs = {"selection": [("selected", "fixed"), ("selected_d1", "selected"),
                           ("selected_d1", "fixed"), ("selected_d1", "base")]}
    tables = []
    for scale, errors in [("z", later[cols].sub(later.actual_fisher_z, axis=0)),
                          ("rho", np.tanh(later[cols]).sub(later.actual_correlation, axis=0))]:
        _, scores = paired(later, errors, pairs, scale)
        tables.append(scores)
    write("selection.csv", records)
    write("selection_scores.csv", pd.concat(tables, ignore_index=True))


def evaluate(pred):
    if not pred.columns.is_unique or pred.duplicated(["forecast_date", "stock"]).any():
        raise ValueError("Duplicate forecasts")
    families = [m for m in pred if m + "_d1" in pred and not m.startswith("rho_")]
    groups = comparisons(families)
    names = sorted({m for items in groups.values() for pair in items for m in pair})
    z = pred[names].sub(pred.actual_fisher_z, axis=0)
    raw = np.tanh(pred[names]).sub(pred.actual_correlation, axis=0)
    offset = [m + s for m in RAW_CHECK for s in ("", "_d1")]
    raw_cols = ["rho_" + m for m in offset]
    raw = pd.concat([raw, pred[raw_cols].sub(pred.actual_correlation, axis=0)], axis=1)
    if not np.isfinite(raw.to_numpy()).all() or not np.isfinite(z.to_numpy()).all():
        raise ValueError("Invalid comparison inputs")
    raw_pairs = dict(groups, raw_offset=list(zip(raw_cols, offset)),
                     raw_vs_fixed=[(m, "fixed") for m in raw_cols],
                     raw_vs_active=[(m, "base") for m in raw_cols],
                     raw_post=[("rho_"+m+"_d1", "rho_"+m) for m in RAW_CHECK])
    zmet, zscore = paired(pred, z, groups, "z")
    rmet, rscore = paired(pred, raw, raw_pairs, "rho")
    write("metrics.csv", pd.concat([zmet, rmet], ignore_index=True))
    write("scores.csv", pd.concat([zscore, rscore], ignore_index=True))
    write("diagnostics.csv", diagnostics(pred))
    write("components.csv", components(pred))
    write("post.csv", conditional(pred))
    selection_check(pred, families)
    print(zscore[zscore.family.isin(["post_one", "calibration", "joint"]) &
                 zscore.model.isin([*REPORT, "fisher_rth_sector"])].iloc[:, 1:11].round(4).to_string(index=False))
