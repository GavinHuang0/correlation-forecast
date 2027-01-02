"""Exploratory follow-up to large pre-open stock-specific gaps in the breadth study."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import residual_breadth as b
from scripts.forecast_transfer import INDEX, KEYS, ROOT, OUT, common, csv

RESULTS = ROOT / "residuals/gap"
OUTPUT = OUT / "residuals/gap"
MODELS = ["gap_fixed", "gap_past", "gap_wrong"]
SHIFT = -.05
PSEUDOCOUNT = 60


def flags(signals):
    """Opposite member three alphabetic ranks away supplies the same-sector placebo."""
    panel = signals[KEYS].sort_values(KEYS).copy()
    panel["large"] = signals.specific.ge(np.log(2.))
    if (panel.duplicated(["forecast_date","stock"]).any() or
            not panel.groupby(["forecast_date","sector"]).size().eq(6).all()):
        raise ValueError("Expected six distinct stocks within each sector and date")
    panel["wrong"] = np.roll(panel.large.to_numpy().reshape(-1,6), 3, axis=1).ravel()
    return panel


def predict(p, signals, baseline):
    q = p[INDEX].copy()
    q["baseline"] = p[baseline]
    aligned = p[KEYS].merge(signals, how="left", on=KEYS, validate="1:1")
    if not p[KEYS].equals(aligned[KEYS]) or aligned.isna().any().any():
        raise ValueError("Misaligned pre-open signals")
    for model in MODELS:
        q[model] = q.baseline
    audit = []
    for fold in b.study.cal.TEST[1:]:
        train = p.fold.lt(fold) & ~p.extended & aligned.large
        test = p.fold.eq(fold) & ~p.extended
        if train.any() and p.end_date[train].max() >= p.forecast_date[p.fold.eq(fold)].min():
            raise ValueError("Unobserved training outcome")
        residual = p.actual_fisher_z[train] - q.baseline[train]
        past = residual.sum() / (len(residual) + PSEUDOCOUNT)
        here, wrong = test & aligned.large, test & aligned.wrong
        q.loc[here, "gap_fixed"] += SHIFT
        q.loc[here, "gap_past"] += past
        q.loc[wrong, "gap_wrong"] += SHIFT
        audit.append(dict(target=p.target.iloc[0], fold=fold, train_rows=train.sum(),
                          last_label=p.end_date[train].max(), first_test=p.forecast_date[p.fold.eq(fold)].min(),
                          shift=past, actual_rows=here.sum(), placebo_rows=wrong.sum()))
    locked = p.extended | p.fold.eq(b.study.cal.TEST[0])
    for name in MODELS:
        np.testing.assert_array_equal(q.loc[locked,name], q.baseline[locked])
    if not np.isfinite(q[MODELS].to_numpy()).all():
        raise ValueError("Invalid correction")
    return q, audit


def matched_probability(p, high):
    """Assign the same count of large moves uniformly over each eligible sector and date."""
    eligible = ~p.extended
    if (high & ~eligible).any():
        raise ValueError("Protected observations cannot receive gap shifts")
    sector_day = [p.forecast_date,p.sector]
    n = eligible.groupby(sector_day).transform("sum")
    k = high.groupby(sector_day).transform("sum")
    return eligible * (k / n.clip(lower=1))


def checks(p, q):
    """Exact expected loss of a uniform permutation with unchanged sector-day exposures."""
    later = p.fold.ne(b.study.cal.TEST[0])
    date = p.loc[later, "forecast_date"]
    sizes = tuple(p.loc[later].groupby("fold").forecast_date.nunique())
    bootstrap = b.weights(sizes)
    high = q.gap_fixed.ne(q.baseline)
    probability = matched_probability(p,high)
    errors = q[["baseline", *MODELS]].sub(p.actual_fisher_z,axis=0)
    loss = errors.pow(2)
    loss["matched"] = (1-probability)*loss.baseline + probability*(errors.baseline+SHIFT)**2
    rows = []
    for sample, mask, models, reference in [
            ("large",high,["gap_fixed","gap_past"],"baseline"),
            ("all",later,[*MODELS,"matched"],"baseline"),
            ("all",later,["gap_fixed"],"matched")]:
        total = loss[mask].sum()
        daily = loss.mul(mask,axis=0).loc[later].groupby(date).sum()
        boot = pd.DataFrame(bootstrap @ daily.to_numpy(), columns=daily.columns)
        for model in models:
            lo, hi = np.quantile(100*(1-boot[model]/boot[reference]), [.025,.975])
            rows.append(dict(target=p.target.iloc[0], sample=sample, model=model, reference=reference,
                             rows=mask.sum(), gain=100*(1-total[model]/total[reference]), lo=lo, hi=hi))
    return rows


def main():
    inputs, audit = b.inputs()
    if any(common.load_json(b.RESULTS / "audit.json")[k] != v for k,v in audit.items()):
        raise ValueError("Breadth input audit mismatch")
    signals = flags(b.signals(inputs))
    hashes = common.load_json(b.study.RESULTS / "audit.json")["output_sha256"]
    rows, subset = [], []
    for target in b.study.TARGETS:
        path = b.study.OUTPUT / f"{target}.parquet"
        if common.sha256_file(path) != hashes[path.as_posix()]:
            raise ValueError(f"Baseline changed for {target}")
        p = pd.read_parquet(path)
        baseline = "extended_"+b.study.primary(target) if target.endswith("_etf") else b.study.BASE
        q, records = predict(p, signals, baseline)
        common.atomic_parquet(OUTPUT / f"{target}.parquet", q)
        rows.extend(records)
        subset.extend(checks(p,q))
        print(target, sum(a["actual_rows"] for a in records),flush=True)
    csv(RESULTS / "training.csv", rows)
    csv(RESULTS / "checks.csv", subset)
    common.atomic_json(RESULTS / "audit.json", dict(breadth_audit=common.sha256_file(b.RESULTS / "audit.json"),
                                                  baseline_hashes=hashes, shift=SHIFT, pseudocount=PSEUDOCOUNT))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
