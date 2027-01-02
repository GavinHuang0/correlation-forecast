"""Independent checks of fitted weights, forecasts, published gains and joint-history contrasts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev, industry_forecasts as ind
from scripts.weight_fit import DEST,DATA,GRID,MODELS,ex,csv,common


def audit():
    hashes = {}
    for mode in ("uniform","similarity","history","branch"):
        for path in (DEST/mode).rglob("audit.json"):
            if path.relative_to(DEST/mode).parts[0] not in ("fits","grid","final","evidence","audit.json"):
                continue
            for name,digest in json.loads(path.read_bytes()).get("files",{}).items():
                if hashes.setdefault(name,digest)!=digest:
                    raise ValueError(f"Inconsistent sources {name}")
    for name,digest in hashes.items():
        if common.sha256_file(Path(name))!=digest:
            raise ValueError(f"Changed data {name}")
    return len(hashes)


def timing(t):
    n = 0
    for mode,total in (("uniform",5),("similarity",2),("history",6)):
        log = pd.read_csv(DEST/mode/f"fits/{t}.csv")
        if len(log)!=48*total or log.duplicated(["fold","rule","sector"]).any():
            raise ValueError("Invalid fit count")
        if mode=="history":
            log = log.rename(columns={"first_valid":"first_validation"})
        if not ((log.last_train<log.first_validation)&(log.last_validation<log.first_test)).all():
            raise ValueError("Unmatured training or validation rows")
        if mode=="uniform":
            for prefix,old in (("train","original_train"),("valid","original_valid")):
                expected = log[old]+(log[prefix+"_rows"]-log[old])*log.rule.map(GRID)
                np.testing.assert_allclose(expected,log[prefix+"_weight"],rtol=0,atol=1e-9)
                assert log[log.rule=="w0"][prefix+"_rows"].equals(log[log.rule=="w0"][old])
        if mode=="similarity":
            ranked = pd.read_csv(DEST/mode/f"choices/{t}.csv")
            if ranked.duplicated(["fold","stock"]).any() or len(ranked)!=160:
                raise ValueError("Inconsistent ranks")
            rank = ranked.groupby(["fold","sector"])
            np.testing.assert_array_equal(rank[["near_weight","rank_weight"]].sum().to_numpy(),np.full((40,2),2.))
            first = log.groupby("fold").first_validation.min()
            if not (ranked.last_label<ranked.fold.map(first)).all():
                raise ValueError("Ranks include future observations")
        n += len(log)
    return n


def verify(t):
    old = pd.read_parquet(ex.DATA/f"final/{t}.parquet")
    prior = pd.read_parquet(ex.ft.OUT/f"learning/final/{t}.parquet")
    tuned = pd.read_parquet(ind.DATA/f"{t}.parquet")
    count = 0
    for mode in ("uniform","similarity","history","branch"):
        d = pd.read_parquet(DATA/mode/f"final/{t}.parquet")
        pd.testing.assert_frame_equal(d[ind.META+["jump","session"]],old[ind.META+["jump","session"]])
        if d.duplicated(ex.ft.INDEX).any() or not d.groupby("forecast_date").size().eq(30).all():
            raise ValueError("Test membership")
        cols = [c for c in d if c.startswith(("partial_","pooled_","separate_"))]
        assert d.loc[d.extended,cols].eq(old.loc[old.extended,"partial_6"],axis=0).all().all()
        if mode=="uniform":
            uniform = d
            for r,tag in [("w0","6"),("w100","10"),("fix100","10fixed")]:
                for m in MODELS:
                    for pre in ("","base_"):
                        np.testing.assert_allclose(d[pre+m+"_"+r],old[pre+m+"_"+tag],atol=1e-10,rtol=0)
        if mode=="branch":
            table = pd.read_csv(DEST/mode/"scores.csv").assign(stage="final")
        else:
            table = pd.read_csv(DEST/mode/"evidence/scores.csv")
        for (stage,scale),rows in table[table.target==t].groupby(["stage","scale"]):
            prefix = "base_" if stage=="base" else ""
            def loss(frame,k):
                a = frame[prefix+k].to_numpy()
                return ((a-old.actual_fisher_z.to_numpy())**2 if scale=="z" else
                        (np.tanh(a)-old.actual_correlation.to_numpy())**2).mean()
            vals = {name:loss(d,name) for name in cols}
            key = "partial_local" if t.startswith("t1") else "partial"
            vals["tuned"] = loss(tuned.rename(columns={"raw_"+key:"base_"+key}),key)
            if mode=="similarity":
                for m in MODELS:
                    for r in ("w0","w50","w100"):
                        vals[m+"_"+r] = loss(uniform,m+"_"+r)
                    vals[m+"_eight"] = (loss(old,m+"_8a")+loss(old,m+"_8b"))/2
            elif mode=="history":
                for m in MODELS:
                    for a in ("2","5","all"):
                        vals[m+"_6y"+a] = loss(prior,m+"_"+a)
                        if a=="all":
                            vals[m+"_10yall"] = loss(old,m+"_10")
                            vals[m+"_8yall"] = (loss(old,m+"_8a")+loss(old,m+"_8b"))/2
                        else:
                            vals[m+"_8y"+a] = (vals[m+"_8ay"+a]+vals[m+"_8by"+a])/2
            elif mode=="branch":
                vals["control"] = loss(uniform,"partial_w0")
                for r in GRID:
                    vals["both_"+r] = loss(uniform,"partial_"+r)
            checked = [100*(1-vals[k]/vals[r]) for k,r in zip(rows.model,rows.reference)]
            np.testing.assert_allclose(checked,rows.gain,atol=1e-8,rtol=0)
            count += len(checked)
    return count,len(old),int(old.extended.sum())


def joint(t):
    old = pd.read_parquet(ex.DATA/f"final/{t}.parquet")
    control = pd.read_parquet(ex.ft.OUT/f"learning/final/{t}.parquet")
    recent = pd.read_parquet(DATA/f"history/final/{t}.parquet")
    keys = [old.fold,old.forecast_date]
    boot = ev.weights(tuple(old.groupby("fold").forecast_date.nunique()))
    rows = []
    for scale in ("z","rho"):
        def loss(values):
            err = values-old.actual_fisher_z if scale=="z" else np.tanh(values)-old.actual_correlation
            return err.pow(2).groupby(keys).mean().to_numpy()
        for m in MODELS:
            for w in ("8","10"):
                def gain(a):
                    x = loss(control[m+"_"+a])
                    def broad(k):
                        return loss(old[m+"_"+k] if a=="all" else recent[m+"_"+k+"y"+a])
                    y = broad(w) if w=="10" else (broad("8a")+broad("8b"))*.5
                    return 100*(1-y.sum()/x.sum()), 100*(1-(boot@y)/(boot@x))
                ref,full = gain("all")
                for age in ("2","5"):
                    alt,short = gain(age)
                    lo,hi = np.percentile(short-full,[2.5,97.5])
                    rows.append(dict(target=t,model=m,width=w,scale=scale,years=age,
                             width_gain=alt,all_width_gain=ref,difference_pp=alt-ref,lo=lo,hi=hi))
    return rows


def main():
    meta = dict(hashes=audit())
    fit_rows=tests=scores=protected=0
    contrasts = []
    for t in ind.TARGETS:
        fit_rows += timing(t)
        n,k,e = verify(t)
        scores += n
        tests += k
        protected += e
        contrasts.extend(joint(t))
    if tests!=59160 or protected!=8744:
        raise ValueError("Different evaluation period")
    csv(DEST/"history/evidence/interactions.csv",contrasts)
    meta.update(fit_records=fit_rows,comparisons=scores,forecasts_per_case=tests,protected=protected)
    common.atomic_json(DEST/"verification.json",meta)
    print(meta)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
