"""Check archive provenance, coverage, maturity, fit records and reported expansion losses."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import expansion_fit as ex, expansion_evidence as ev
from scripts.expansion_prices import symbols
from scripts.forecast_transfer import common, csv


def check_files():
    sources = {}
    for path in ["context/features.json",*(f"{d}/audit.json" for d in
                  ("core","control","base","final","evidence","sensitivity"))]:
        hashes = json.loads((ex.DEST/path).read_bytes())["files"]
        for name,digest in hashes.items():
            if sources.setdefault(name,digest)!=digest:
                raise ValueError(f"Inconsistent hashes for {name}")
    for name,digest in sources.items():
        if common.sha256_file(Path(name)) != digest:
            raise ValueError(f"Changed archive {name}")
    return len(sources)


def count_labels(p,spec,variants):
    rows = []
    original = p.stock.isin(variants["6"])
    for fold in ex.base.FOLDS:
        key = fold["name"]
        tr,va,te = ex.blocks(p,spec,fold,original)
        if not original[te].all():
            raise ValueError("Training-only name evaluated")
        for period,idx in (("train",tr),("validation",va)):
            data = p.loc[idx,["sector","stock","forecast_date"]]
            keep = original.loc[idx]
            originals = data[keep].groupby(ex.STAMP).size()
            added = data[~keep]
            if (not originals.eq(6).all()
                    or not pd.MultiIndex.from_frame(added[ex.STAMP]).isin(originals.index).all()):
                raise ValueError("Changed date eligibility")
            lengths = originals.groupby(level=0).size()
            for (sector,name),used in added.groupby(["sector","stock"]).size().items():
                n = lengths.loc[sector]
                rows.append(dict(target=spec.name,fold=key,sector=sector,stock=name,period=period,
                                 eligible=n,used=used,lost=n-used))
    return rows


def check_fits(t):
    original = pd.read_csv(ex.DEST/f"control/{t}.csv").assign(variant="6")
    expanded = pd.read_csv(ex.DEST/f"base/{t}.csv")
    all_fits = pd.concat([original,expanded],ignore_index=True)
    keys = ["fold","variant","sector"]
    if (len(all_fits)!=240 or all_fits.duplicated(keys).any()
             or not ((all_fits.last_train<all_fits.first_valid)&
                     (all_fits.last_valid<all_fits.first_test)).all()):
        raise ValueError("Unexpected fit count or timing")
    cols = ["train","valid","test","train_stocks","valid_stocks","test_stocks"]
    totals = all_fits[all_fits.sector=="pooled"].set_index(keys[:2])[cols].sort_index()
    by_sector = all_fits[all_fits.sector!="pooled"].groupby(keys[:2])[cols].sum()
    pd.testing.assert_frame_equal(totals,by_sector)
    rules = ["alpha","ratio","trees","tree_weight"]
    indexed = all_fits.set_index(keys)
    pd.testing.assert_frame_equal(indexed.xs("6",level="variant")[rules].sort_index(),
                                  indexed.xs("10fixed",level="variant")[rules].sort_index())
    if not totals.test_stocks.eq(30).all() or not totals.xs("10",level="variant").train_stocks.eq(50).all():
        raise ValueError("Wrong training or testing width")
    return totals.reset_index().assign(target=t)


def profiles(p,spec,variants):
    """Compare label distributions on matched sector-dates before scorecard testing."""
    original = p.stock.isin(variants["6"])
    first = next(f for f in ex.base.FOLDS if f["name"]=="fold_10")
    tr,va,_ = ex.blocks(p,spec,first,original)
    ids = tr.append(va)
    used = p.loc[ids,["sector","forecast_date",spec.correlation_column]].copy()
    used["group"] = np.where(original.loc[ids],"original","added")
    by_date = used.groupby(["sector","forecast_date","group"])[spec.correlation_column].mean()
    paired = by_date.unstack().dropna()
    stats = paired.groupby(level=0).mean()
    stats["difference"] = stats.added - stats.original
    stats["dates"] = paired.groupby(level=0).size()
    stats["target"] = spec.name
    return stats.reset_index()


def verify_scores(t,table):
    d = pd.read_parquet(ex.DATA/f"final/{t}.parquet")
    for stage,prefix in (("base","base_"),("final","")):
        for scale in ("z","rho"):
            data = d[[prefix+n for n in ev.NAMES]].set_axis(ev.NAMES,axis=1)
            y = d.actual_fisher_z if scale=="z" else d.actual_correlation
            if scale=="rho":
                data = np.tanh(data)
            loss = data.sub(y,axis=0).pow(2).mean()
            subset = table[(table.target==t)&(table.stage==stage)&(table.scale==scale)
                           &(table.family=="width")]
            if len(subset)!=6:
                raise ValueError("Incomplete comparisons")
            for row in subset.itertuples():
                name = row.model
                mean = (loss[name+"a"]+loss[name+"b"])*.5 if name.endswith("_8") else loss[name]
                np.testing.assert_allclose(100*(1-mean/loss[row.reference]),row.gain,atol=1e-8,rtol=0)
    return len(d),int(d.extended.sum())


def main():
    nfiles = check_files()
    p = ex.panel()
    designs = ex.designs()
    labels,fit_logs,profile = [],[],[]
    total,protected = 0,0
    table = pd.read_csv(ev.DEST/"scores.csv")
    for spec in ex.ft.core.target_specs():
        labels.extend(count_labels(p,spec,designs))
        profile.append(profiles(p,spec,designs))
        fit_logs.append(check_fits(spec.name))
        n,k = verify_scores(spec.name,table)
        total += n
        protected += k
    counts = pd.DataFrame(labels)
    support = pd.concat(fit_logs,ignore_index=True)
    if (len(counts)!=4*8*2*20 or set(counts.stock)!=set(symbols()) or
            total!=59160 or protected!=8744 or (counts.lost<0).any()):
        raise ValueError("Unexpected sample support")
    csv(ex.DEST/"training_counts.csv",counts)
    csv(ex.DEST/"training_profiles.csv",pd.concat(profile,ignore_index=True))
    csv(ex.DEST/"fit_summary.csv",support)
    report = dict(hashes_checked=nfiles,extra_stock_dates=len(p)-58500,
                  test_stock_forecasts=total,protected=protected,primary_scores_checked=96,
                  original_stocks=len(designs["6"]),training_stocks=len(designs["10"]))
    common.atomic_json(ex.DEST/"verification.json",report)
    print(report)


if __name__=="__main__":
    main()
