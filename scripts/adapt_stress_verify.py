"""Cross-check source hashes, fold chronology and all published 1E comparisons."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.adapt_stress_market import DEST,DATA,ft


def inputs():
    hashes = {}
    for f in [DEST/"market.json", DEST/"control.json", DEST/"omit/audit.json", *DEST.glob("*/scores.json")]:
        record = json.loads(f.read_bytes())
        for p,digest in {**record["files"],**record.get("bars",{})}.items():
            if hashes.setdefault(p,digest)!=digest:
                raise ValueError(f"Inconsistent file hashes for {p}")
    for name,digest in hashes.items():
        if ft.common.sha256_file(Path(name))!=digest:
            raise ValueError(f"Changed file {name}")
    return len(hashes)


def timing(kind):
    table = pd.concat([pd.read_csv(DEST/kind/f"{spec.name}.csv") for spec in ft.core.target_specs()])
    if table.duplicated(["target","fold","sector","rule"]).any() or not ((table.last_label<table.first_validation)&
            (table.last_valid_label<table.first_test)&(table.last_end<="2026-06-30")).all():
        raise ValueError("Timing or duplicate issue")
    if kind=="omit" and (table.removed<=0).any():
        raise ValueError("Missing ablation")
    return len(table)


def check(kind):
    scores = pd.read_csv(DEST/kind/"scores.csv")
    episodes = pd.read_csv(DEST/kind/"episodes.csv")
    segments = pd.read_csv(DEST/kind/"segments.csv")
    base = DATA.parent/"base" if kind=="native" else DATA/kind
    seen = 0
    for spec in ft.core.target_specs():
        target = spec.name
        d = pd.read_parquet(base/f"{target}.parquet")
        if kind=="native":
            omitted = pd.read_parquet(DATA/f"omit/{target}.parquet")
            d = d.merge(omitted[ft.INDEX+["omit19","omit20"]],on=ft.INDEX,how="left",validate="one_to_one")
        m = pd.read_parquet(DATA/f"market{1 if spec.horizon=='t1' else 5}.parquet")
        hits = m.loc[m.change>=.15,"forecast_date"]
        for family in ["history","omissions"]:
            main = d if family=="history" else d[d.forecast_date>="2021-01-01"]
            for scale in ["z","rho"]:
                def subset(table):
                    return table[(table.target==target)&(table.family==family)&(table.scale==scale)]
                names = list(subset(scores).rule.unique())+["full"]
                pred = main[names]
                err = (pred.sub(main.actual_fisher_z,axis=0) if scale=="z" else
                        np.tanh(pred).sub(main.actual_correlation,axis=0))
                groups = subset(segments)
                assert set(names)==set(groups.rule.unique())
                for sample,mask,table in [("all",main.forecast_date.notna(),scores),
                                           ("jump",main.forecast_date.isin(hits),episodes)]:
                    loss = err.loc[mask].pow(2).mean()
                    gain = 100*(1-loss/loss["full"])
                    log = subset(table)
                    np.testing.assert_allclose(log.gain,gain.loc[log.rule],atol=1e-8,rtol=0)
                    seen+=len(log)
                    rows = groups[groups["sample"]==sample]
                    np.testing.assert_allclose(rows.mse,loss.loc[rows.rule],atol=1e-9,rtol=0)
                    np.testing.assert_allclose(rows.bias,err.loc[mask].mean().loc[rows.rule],atol=1e-9,rtol=0)
                    assert rows.rows.eq(mask.sum()).all()
    if seen!=len(scores)+len(episodes):
        raise ValueError("Unverified scores")
    return seen


if __name__=="__main__":
    result = dict(hashes=inputs(),fits=sum(timing(k) for k in ["ridge","lag","omit"]),
                  comparisons=sum(check(k) for k in ["ridge","lag","native"]))
    ft.common.atomic_json(DEST/"verification.json",result)
    print(result)
