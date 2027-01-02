"""Independent point-estimate, chronology and archive checks for the 1D experiments."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.adapt_fit import ft,ind,ROOT,OUT,common,INDEX,LABELS,MODELS,DATE
from scripts.adapt_replay import CAL,BASE,STATIC,ONLINE,CROSS,MORE,COMBINE


def audit():
    files={}
    for key in ("fits","final","evidence","gate","earlier"):
        for name,h in json.loads((ROOT/key/"audit.json").read_bytes())["files"].items():
            if h!=files.setdefault(name,h):
                raise ValueError("Inconsistent file "+name)
    for name,h in files.items():
        if common.sha256_file(Path(name))!=h:
            raise ValueError("Archive changed "+name)
    return len(files)


def point(table,d):
    def mse(col):
        z=d[col].to_numpy()
        y=(z-d.actual_fisher_z.to_numpy() if scale=="z" else np.tanh(z)-d.actual_correlation.to_numpy())
        return y@y/len(y)
    for scale,g in table.groupby("scale"):
        vals={k:mse(k) for k in set(g.model)|set(g.reference)}
        estimates=[100*(1-vals[m]/vals[r]) for m,r in zip(g.model,g.reference)]
        np.testing.assert_allclose(g.gain,estimates,rtol=0,atol=1e-8)
    return len(table)


def verify(t):
    files=pd.read_csv(ROOT/f"fits/{t}.csv")
    if len(files)!=870 or files.duplicated(["fold","rule","sector"]).any():
        raise ValueError("Unexpected number of jobs")
    assert (files.last_train<files.first_validation).all() and (files.last_validation<files.first_test).all()
    assert (files.effective>0).all() and (files.effective<=files.train+files.validation+1e-6).all()
    memory=pd.read_csv(ROOT/f"final/{t}.csv")
    assert (memory.earlier_end<memory.first_test).all() and (memory.min_lag>=1).all()
    raw=pd.read_parquet(OUT/f"base/{t}.parquet")
    old=pd.read_parquet(ft.OUT/f"learning/final/{t}.parquet")
    tuned=pd.read_parquet(ind.DATA/f"{t}.parquet")
    key="partial_local" if t.startswith("t1") else "partial"
    p=pd.read_parquet(OUT/f"final/{t}.parquet")
    meta=ind.META+["jump","session"]
    pd.testing.assert_frame_equal(old[meta],p[meta])
    assert not p.duplicated(INDEX).any() and p.groupby(DATE).stock.nunique().eq(30).all()
    assert raw.fold.nunique()==13 and not raw.duplicated(INDEX).any()
    rows=raw.set_index(INDEX).loc[pd.MultiIndex.from_frame(p[INDEX])]
    np.testing.assert_allclose(rows[LABELS],p[LABELS],rtol=0,atol=1e-10)
    np.testing.assert_allclose(rows[list(MODELS)],p[["base_"+k for k in MODELS]],rtol=0,atol=1e-10)
    np.testing.assert_allclose(p[["tuned","base_tuned"]],tuned[[key,"raw_"+key]],atol=1e-10,rtol=0)
    levels=[*BASE,*STATIC,*ONLINE,*MORE,*[k+"_"+m for k in CROSS for m in ("m126","split")],
            *[k+"_"+m for k in COMBINE for m in ("online63","online252")]]
    assert p.loc[p.extended,levels].eq(tuned.loc[p.extended,key],axis=0).all().all()
    short=p.copy()
    short[list(BASE)]=p[["base_"+k for k in BASE]].to_numpy()
    scores=pd.read_csv(ROOT/"evidence/scores.csv")
    main=scores[scores.target==t]
    total=point(main[main["sample"]=="base"],short)+point(main[main["sample"]=="final"],p)
    earlier=pd.read_csv(ROOT/"earlier/scores.csv")
    earlier=earlier[earlier.target==t]
    history=pd.read_parquet(OUT/f"earlier/{t}.parquet")
    early=history[DATE]<pd.Timestamp("2024-07-01")
    for tag,part in [("early",history[early]),("recent",history[~early]),("combined",history)]:
        total+=point(earlier[earlier["sample"]==tag],part)
    if t.startswith("t2"):
        gate=pd.read_csv(ROOT/"gate/scores.csv")
        for label,source in [("2020_base","base"),("final","final")]:
            d=pd.read_parquet(OUT/f"gate/{source}/{t}.parquet")
            total+=point(gate[(gate.target==t)&(gate["sample"]==label)],d)
    return dict(fits=len(files),predictions=len(p),earnings=int(p.extended.sum()),
                scored=total,base_rows=len(raw),final_models=len(levels))


def main():
    record=dict(hashes=audit(),targets={t:verify(t) for t in ind.TARGETS})
    if (sum(r["predictions"] for r in record["targets"].values())!=59160 or
            sum(r["earnings"] for r in record["targets"].values())!=8744):
        raise ValueError("Expected sample sizes")
    common.atomic_json(ROOT/"verification.json",record)
    print(record)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
