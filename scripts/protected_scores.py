"""Score frozen forecasts against realized release dates with paired full-grid blocks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import protected_actual as actual, protected_calibration as c
from scripts.forecast_evidence import weights, simultaneous
from scripts.forecast_transfer import common, csv

BASE, RESULTS = c.BASE, c.RESULTS


def samples(p):
    """Masks are strictly downstream of calibration and are never exported to fitting."""
    own = p.actual_event | p.actual_post
    events, sessions = actual._archive()
    ends = sessions.get_indexer(p.end_date)
    # Check the trading day immediately after the forecast window. Never infer
    # 'no earnings' at the right boundary, where that session is unavailable.
    valid = ends + 1 < len(sessions)
    before = np.zeros(len(p), dtype=bool)
    keys = pd.MultiIndex.from_arrays([sessions[ends[valid]+1], p.stock[valid]])
    before[valid] = keys.isin(pd.MultiIndex.from_frame(events[["reaction_date", "stock"]]))
    near = before | own | p.actual_day2
    outside = valid & ~near
    return dict(all=np.ones(len(p), dtype=bool), flagged=p.event, post=p.post,
                protected=p.own, ordinary=~p.own, actual_event=p.actual_event,
                actual_post=p.actual_post, actual_ordinary=~own, day1=p.actual_day1,
                day2=p.actual_day2, before=before, peer_only=p.actual_peer & ~own,
                no_reports=~(own | p.actual_peer), near=near, outside=outside,
                outside_sector=outside & ~p.actual_peer)


def grouped_loss(error, mask):
    """Sum within day, retaining every zero-eligible date for block resampling."""
    if error.shape[0] != len(mask) or len(mask) % 30:
        raise ValueError("Expected aligned, complete dates")
    squared = error.reshape(-1, 30, error.shape[1])**2
    return np.einsum("ijk,ij->ik", squared, np.asarray(mask).reshape(-1, 30))


def paired(daily, fold_sizes, draws, longer, refs):
    """Per-candidate gains, simultaneous intervals and fold scores against paired refs."""
    def gain(arr):
        return 100 * (1 - arr[..., 1:] / arr[..., refs])
    fold_sums = np.add.reduceat(daily, np.r_[0, np.cumsum(fold_sizes)[:-1]], axis=0)
    if (fold_sums <= 0).any() or (draws <= 0).any() or (longer <= 0).any():
        raise ValueError("Empty or zero-loss resample")
    point, boot = gain(daily.sum(axis=0)), gain(draws)
    # 95% intervals and a conservative Bonferroni correction for four targets.
    lo4, lo, hi, hi4 = np.quantile(boot, [.00625, .025, .975, .99375], axis=0)
    lo20, hi20 = np.quantile(gain(longer), [.025,.975], axis=0)
    left, right = simultaneous(point, boot)
    folds = gain(fold_sums)
    return dict(gain=point, lo=lo, hi=hi, lo20=lo20, hi20=hi20, four_lo=lo4, four_hi=hi4,
                family_lo=left, family_hi=right, wins=(folds > 1e-9).sum(axis=0),
                **dict(zip(c.cal.TEST, folds)))


def score(p, masks, names):
    target = p.target.iloc[0]
    if (not p.forecast_date.is_monotonic_increasing or not p.groupby("forecast_date").size().eq(30).all()
            or p.duplicated(["forecast_date", "stock"]).any() or tuple(p.fold.unique()) != c.cal.TEST):
        raise ValueError("Unbalanced or unordered panel")
    sizes = tuple(p.groupby("fold").forecast_date.nunique())
    first, second = weights(sizes), weights(sizes, 20)
    pred = p[[BASE, *names]].to_numpy()
    rules = [next(r for r in c.RULES if name.endswith("_"+r)) for name in names]
    arms = [name[:-len(rule)-1] for name, rule in zip(names, rules)]
    references = {BASE: np.zeros(len(names), dtype=int),
                  "full": np.array([names.index("full_"+r)+1 for r in rules])}
    errors = {"z": pred-p.actual_fisher_z.to_numpy()[:, None],
              "rho": np.tanh(pred)-p.actual_correlation.to_numpy()[:, None]}
    blocks = []
    for sample, mask in masks.items():
        mask = np.asarray(mask)
        for scale, error in errors.items():
            daily = grouped_loss(error, mask)
            draws, longer = first @ daily, second @ daily
            bias = error[mask].mean(axis=0)
            rmse = np.sqrt(daily.sum(axis=0)/mask.sum())
            for ref, idx in references.items():
                stats = paired(daily, sizes, draws, longer, idx)
                changed = (pred[mask, 1:] != pred[mask][:, idx]).sum(axis=0)
                block = pd.DataFrame(dict(target=target, sample=sample, rows=mask.sum(),
                        dates=mask.reshape(-1, 30).any(axis=1).sum(), scale=scale, ref=ref,
                        rule=rules, arm=arms, main_rule=np.array(rules)==c.primary(target),
                        changed=changed, bias=bias[1:], ref_bias=bias[idx],
                        rmse=rmse[1:], ref_rmse=rmse[idx], **stats))
                blocks.append(block[block.arm.ne("full")] if ref == "full" else block)
    return pd.concat(blocks, ignore_index=True)


def diagnostic(p, names, masks):
    target = p.target.iloc[0]
    e = p[[BASE, *names]].sub(p.actual_fisher_z, axis=0).pow(2)
    parts = []
    for sector in sorted(p.sector.unique()):
        parts.extend([("sector", sector, p.sector.eq(sector)),
                      ("exclude_sector", sector, p.sector.ne(sector))])
    parts.extend(("exclude_half", f, p.fold.ne(f)) for f in c.cal.TEST)
    if c.cal.HORIZONS[target] == 5:
        pos = c.cal.cal.sessions().get_indexer(p.forecast_date)
        parts.extend(("phase", str(k), pos % 5 == k) for k in range(5))
    records = []
    for sample in ("all", "ordinary", "actual_ordinary", "outside"):
        for kind, value, keep in parts:
            mask = keep & masks[sample]
            sums = e[mask].sum()
            for name in names:
                records.append(dict(target=target, model=name, sample=sample, group=kind, value=value,
                                    rows=mask.sum(), gain=100*(1-sums[name]/sums[BASE])))
    return records


def coverage(p, masks, names):
    target = p.target.iloc[0]
    diff = p[names].sub(p[BASE], axis=0).abs()
    rows = []
    extra = {"missed": p.actual_event & ~p.event, "added_week": p.week_uncertain & ~p.own,
             "added_buffer": p.uncertain & ~p.own}
    for group, mask in {**masks, **extra}.items():
        if not mask.any():
            continue
        changes = diff[mask]
        for name in names:
            rows.append(dict(target=target, model=name, sample=group, rows=int(mask.sum()),
                             changed=int(changes[name].gt(0).sum()), max_abs_z=changes[name].max()))
    return rows


def main():
    scores, details, checks = [], [], []
    inputs = common.load_json(RESULTS / "audit.json")["output_sha256"]
    for t in c.TARGETS:
        path = c.OUTPUT / f"{t}.parquet"
        if inputs[path.as_posix()] != common.sha256_file(path):
            raise ValueError("Forecast hash mismatch")
        p = actual.add_actual(pd.read_parquet(path))
        masks = samples(p)
        names = [a+"_"+r for r in c.RULES for a in c.ARMS]
        out = score(p, masks, names)
        scores.append(out)
        checks.extend(coverage(p, masks, names))
        details.extend(diagnostic(p, names, masks))
        print(t, out.query("scale=='z' and main_rule and ref=='anchor_joint' and sample=='all'")[
            ["arm","gain","lo","hi","wins"]].round(4).to_string(index=False), flush=True)
    result = pd.concat(scores, ignore_index=True)
    for scale in ("z", "rho"):
        data = result[result.scale == scale]
        csv(RESULTS / f"scores_{scale}.csv", data)
    main = result.query("scale=='z' and main_rule and ref=='anchor_joint'")
    csv(RESULTS / "summary.csv", main[main["sample"].isin(["all", "actual_event", "actual_post",
                                                            "ordinary", "actual_ordinary", "near", "outside"])])
    csv(RESULTS / "coverage.csv", checks)
    csv(RESULTS / "sensitivity.csv", details)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
