"""Paired tests shared by the forecast transfer, components and regime experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.earnings_persistence_analysis import weights
from scripts.forecast_transfer import INDEX, OUT, ROOT, TARGETS, KINDS, BLOCKS, common, csv
from scripts import transfer_calibration as cal


def simultaneous(point, samples):
    """Centered maximum standardized deviations within one named group of tests."""
    sd = samples.std(axis=0, ddof=1)
    keep = sd > 1e-10
    if not np.isfinite(samples).all():
        raise ValueError("Incomplete bootstrap")
    if not keep.any():
        return point.copy(), point.copy()
    values = samples[:, keep]
    crit = np.quantile(np.max(np.abs((values - values.mean(axis=0)) / sd[keep]), axis=1), .95)
    return point - crit * sd, point + crit * sd


def evaluate(pred, groups, sample="main", raw=True):
    """Pool squared errors. Resample contiguous dates within folds, keeping stocks together."""
    if pred.duplicated(INDEX).any() or pred.target.nunique() != 1:
        raise ValueError("Invalid forecast panel")
    names = sorted({name for cases in groups.values() for pair in cases for name in pair})
    data = pred[names].astype(float)
    y = pred.actual_fisher_z
    if not np.isfinite(data.to_numpy()).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite predictions")
    dates = [pred.fold, pred.forecast_date]
    sizes = tuple(pred.groupby("fold").forecast_date.nunique())
    boot, long = weights(sizes), weights(sizes, 20)
    metrics, scores = [], []
    errors = {"z": data.sub(y, axis=0)}
    if raw:
        errors["rho"] = np.tanh(data).sub(pred.actual_correlation, axis=0)
    for scale, err in errors.items():
        common_fields = dict(target=pred.target.iloc[0], sample=sample, scale=scale, rows=len(pred),
                             dates=sum(sizes))
        daily = err.pow(2).groupby(dates).sum()
        folds = daily.groupby(level=0).sum()
        sums = daily.to_numpy()
        draws, checks = boot @ sums, long @ sums
        metrics.append(pd.DataFrame(dict(**common_fields, model=names, bias=err.mean().values,
                                         mae=err.abs().mean().values, rmse=np.sqrt(sums.sum(0)/len(pred)))))
        for family, cases in groups.items():
            models, refs = zip(*cases)
            i, j = (daily.columns.get_indexer(cols) for cols in (models, refs))
            def gain(loss):
                return 100 * (1 - loss[..., i]/loss[..., j])
            point, sampled = gain(sums.sum(0)), gain(draws)
            lo, hi = np.percentile(sampled, [2.5, 97.5], axis=0)
            sim_lo, sim_hi = simultaneous(point, sampled)
            lo20, hi20 = np.percentile(gain(checks), [2.5, 97.5], axis=0)
            fold_gains = gain(folds.to_numpy())
            scores.append(pd.DataFrame(dict(**common_fields, family=family, model=models, reference=refs,
                gain=point, lo=lo, hi=hi, sim_lo=sim_lo, sim_hi=sim_hi, lo20=lo20, hi20=hi20,
                wins=(fold_gains > 1e-9).sum(axis=0), **dict(zip(folds.index, fold_gains)))))
    return pd.concat(scores, ignore_index=True), pd.concat(metrics, ignore_index=True)


def breakdown(p, pairs, *, omit_halves=False):
    """Preserve original weights in each subset. Exclusion changes scoring only."""
    names = sorted(set(k for pair in pairs for k in pair))
    z = p[names].sub(p.actual_fisher_z, axis=0)
    loss = z**2
    rows = []
    masks = [("calendar", "flagged", p.event), ("calendar", "other", ~p.event),
             ("timing", "post1", p.day1), ("period", "omit_2025H1", p.fold.ne("fold_11"))]
    if omit_halves:
        masks.extend(("omit_half", fold, p.fold.ne(fold)) for fold in sorted(p.fold.unique()))
    for sec in p.sector.unique():
        masks.extend([("sector", sec, p.sector.eq(sec)), ("omit_sector", sec, p.sector.ne(sec))])
    if "stress" in p:
        masks.extend([("market", "stress", p.stress), ("market", "ordinary", ~p.stress)])
    numer = loss.sum()
    for group, value, mask in masks:
        if not mask.any():
            continue
        total, bias = loss[mask].sum(), z[mask].mean()
        for a, b in pairs:
            rows.append(dict(target=p.target.iloc[0], group=group, value=value, rows=mask.sum(),
                             dates=p.forecast_date[mask].nunique(), model=a, reference=b,
                             gain=100*(1-total[a]/total[b]), bias=bias[a], ref_bias=bias[b],
                             saved_pp=100*(total[b]-total[a])/numer[b]))
    return pd.DataFrame(rows)


def select_prior(p, names, label="selected"):
    """Select on cumulative earlier test losses, with the reference a permitted choice."""
    pieces, rows = [], []
    for fold in sorted(p.fold.unique())[1:]:
        past = p[p.fold.lt(fold)]
        current = p[p.fold.eq(fold)].copy()
        if past.end_date.max() >= current.forecast_date.min():
            raise ValueError("Selection leakage")
        chosen = past[names].sub(past.actual_fisher_z, axis=0).pow(2).sum().idxmin()
        current[label] = current[chosen]
        pieces.append(current)
        rows.append(dict(target=p.target.iloc[0], fold=fold, method=label, chosen=chosen,
                         prior_rows=len(past), last_label=past.end_date.max(),
                         first_test=current.forecast_date.min()))
    return pd.concat(pieces, ignore_index=True), rows


def record(stage, target, p, groups, detail, menu, extra=None):
    path = ROOT / stage / target
    common.atomic_parquet(OUT / stage / f"{target}_scored.parquet", p)
    scores, metrics = evaluate(p, groups)
    later, choices = select_prior(p, menu)
    comparisons = [("selected", "prior"), ("selected", "active")]
    if "anchor_joint" in p and target != "t2_loo":
        comparisons.append(("selected", "anchor_joint"))
    if extra is not None:
        other, more = select_prior(p, extra, label="direct_pick")
        if not other[INDEX].equals(later[INDEX]):
            raise ValueError("Unpaired selection")
        later["direct_pick"] = other.direct_pick
        comparisons.extend([("selected", "direct_pick"), ("direct_pick", "prior")])
        choices.extend(more)
    next_scores, next_metrics = evaluate(later, {"earlier_choice": comparisons}, "later")
    csv(path/"selection.csv", choices)
    csv(path/"scores.csv", pd.concat([scores, next_scores], ignore_index=True))
    csv(path/"metrics.csv", pd.concat([metrics, next_metrics], ignore_index=True))
    csv(path/"subsets.csv", breakdown(p, detail))
    for subset in [scores.query("scale=='z' and family=='primary'"), next_scores.query("scale=='z'")]:
        print(subset[["target", "model", "reference", "gain", "lo", "hi", "wins"]].round(4).to_string(index=False),
              flush=True)


def route(t):
    return "mix" if t == "t2_etf" else "tree"


def models():
    return [b+"_"+k for b in BLOCKS for k in KINDS]


def menu_transfer():
    return ["prior"]+[m+"_"+s for m in models() for s in ("post", "joint")]


def transfer(t):
    data = pd.read_parquet(OUT/"transfer"/f"{t}.parquet")
    early = data[data.fold.lt("fold_09")]
    groups = {k: [(b+"_"+k, "orig_"+k) for b in BLOCKS[1:]] for k in KINDS}
    sc, met = evaluate(early, groups, "earlier")
    csv(ROOT/"transfer"/t/"earlier.csv", sc)
    p = cal.calibrate(t, data, models())
    ref = "orig_"+route(t)
    np.testing.assert_allclose(p[ref], p.active, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(p[ref+"_post"], p.prior, atol=1e-7, rtol=1e-7)
    main = "both_"+route(t)
    groups = {"primary": [(main+"_post", "prior")],
              "fixed_post": [(m+"_post", "prior") for m in models() if m != ref],
              "joint": [(m+"_joint", "prior") for m in models()],
              "active": [(m+s, "active") for m in models() for s in ("_post","_joint")],
              "direct": [(m, "active") for m in models() if m != ref],
              "timing": [(m+"_post", m+"_calendar") for m in models()],
              "joint_post": [(m+"_joint", m+"_joint0") for m in models()],
              "calibration": [(m+a,m+b) for m in models() for a,b in
                              [("_calendar",""),("_level","_post"),("_sector","_level"),("_joint","_sector")]]}
    for k in KINDS:
        groups["inputs_"+k] = [(a+"_"+k+"_post", b+"_"+k+"_post") for a,b in
              [("fisher","orig"), ("short","orig"), ("brief","short"), ("brief","orig"),
               ("regular","orig"), ("both","regular"), ("both","brief"), ("both","orig"), ("night","both")]]
    pairs = [(m+"_"+s, "prior") for m in models() for s in ("post","joint")]
    record("transfer", t, p, groups, pairs, menu_transfer())


if __name__ == "__main__":
    import sys
    with threadpool_limits(limits=1):
        for target in sys.argv[1:] or TARGETS:
            transfer(target)
