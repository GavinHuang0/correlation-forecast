"""Recalculate all 1F.2 paired gains, cohort, chronology and data hashes."""
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from scripts.extend_fit import ROOT,OUT,PANEL,ft,ind,ex,START,SEMI,common,DATE,INDEX,LABELS
from scripts.extend_replay import joint,primary,model_tags,cases,META
from scripts.extend_panel import check_grid,CALENDAR


def source_hashes():
    hashes={}
    for name in ("prices/audit","core/audit","context/audit","context/controls","panel/audit",
                 "panel/overlap","control/audit","extended/audit","final/audit","evidence/audit",
                 "checks/audit","jump/audit"):
        entry=json.loads((ROOT/(name+".json")).read_bytes())
        for key in ("files","inputs","output","hashes"):
            if not isinstance(entry.get(key),dict):
                continue
            for path,sha in entry[key].items():
                if sha!=hashes.setdefault(path,sha):
                    raise ValueError("Inconsistent source hashes "+path)
    for path,sha in hashes.items():
        if common.sha256_file(Path(path))!=sha:
            raise ValueError("Source changed "+path)
    return len(hashes)


def verify_gain(panel,score):
    count=0
    for (scope,scale),g in score.groupby(["scope","scale"]):
        use=panel.sector.eq(SEMI)
        if scope=="all":
            use=panel.stock.notna()
        elif scope=="other4":
            use=~use
        d=panel[use]
        keys=sorted(set(g.model)|set(g.reference))
        vals=d[keys].to_numpy()
        loss=(vals-d.actual_fisher_z.to_numpy()[:,None] if scale=="z"
              else np.tanh(vals)-d.actual_correlation.to_numpy()[:,None])**2
        value=dict(zip(keys,np.mean(loss,axis=0)))
        recalc=np.array([100*(1-value[m]/value[r]) for m,r in zip(g.model,g.reference)])
        np.testing.assert_allclose(recalc,g.gain,rtol=0,atol=1e-8)
        if not (g.rows==len(d)).all() or not (g.dates==d[DATE].nunique()).all():
            raise ValueError("Different comparison dates")
        count+=len(g)
    return count


def main():
    panel=pd.read_parquet(PANEL)
    sessions=pd.DatetimeIndex([r["date"] for r in json.loads(CALENDAR.read_bytes())["sessions"]])
    check_grid(panel,sessions)
    orig=ex.panel(controls=True)
    pd.testing.assert_frame_equal(panel.loc[panel[DATE]>=START,orig.columns].reset_index(drop=True),
                                  orig,check_exact=True)
    score=pd.read_csv(ROOT/"evidence/scores.csv")
    report={}
    for spec in ft.core.target_specs():
        t=spec.name
        rows=score[score.target==t]
        d=pd.read_parquet(OUT/f"final/{t}.parquet")
        ref=pd.read_parquet(ft.OUT/f"adaptation/final/{t}.parquet")
        pd.testing.assert_frame_equal(d[META],ref[META],check_exact=True)
        np.testing.assert_allclose(d["control_"+primary(t)],ref.tuned,atol=1e-10,rtol=0)
        historical=joint(t)
        positions=pd.MultiIndex.from_frame(d[INDEX])
        match=historical.set_index(INDEX).loc[positions]
        np.testing.assert_array_equal(match[LABELS],d[LABELS])
        names=[]
        for tag in model_tags(t):
            names.extend([f"{k}_{tag}" for k in ("control",*cases(t),"hold")])
            semis=d.sector.eq(SEMI)
            np.testing.assert_array_equal(d.loc[semis,"hold_"+tag],d.loc[semis,"control_"+tag])
            raw=historical.sector.ne(SEMI)
            np.testing.assert_allclose(historical.loc[raw,"hold_"+tag],historical.loc[raw,"four_"+tag],rtol=0,atol=0,equal_nan=True)
        np.testing.assert_array_equal(d[["base_"+k for k in names]],match[names])
        if not d.loc[d.extended,names].eq(ref.loc[d.extended,"tuned"],axis=0).all().all():
            raise ValueError("Different earnings forecast")
        earlier=panel[panel[DATE]<START]
        eligible=earlier[spec.response_column].notna() & earlier[spec.persistence_column].notna()
        counts={}
        for a in cases(t):
            if a=="plus":
                include=eligible
            elif a=="all":
                include=eligible&~earlier.loo_only
            else:
                first={"short":"2016-12-28","warm":"2016-01-04","four":"2013-01-01"}[a]
                include=eligible&earlier.sector.ne(SEMI)&earlier[DATE].ge(first)
            counts[a]=int(include.sum())
        base=pd.read_csv(ROOT/f"control/{t}.csv")
        log=pd.read_csv(ROOT/f"extended/{t}.csv")
        merged=log.merge(base,on=["target","model","sector","fold"],suffixes=("","_old"),validate="m:1")
        if len(merged)!=len(base)*len(counts) or len(merged)!=len(log):
            raise ValueError("Missing fit record")
        if not ((merged.last_label<merged.first_valid)&(merged.last_valid_label<merged.first_test)
                 &(merged.valid==merged.valid_old)&(merged.test==merged.test_old)
                 &(merged.train-merged.train_old==merged.added)).all():
            raise ValueError("Invalid changes in train or holdouts")
        pool=merged[merged.sector=="pooled"]
        if not pool.history.map(counts).eq(pool.added).all():
            raise ValueError("History count mismatch")
        n=verify_gain(d,rows[rows["sample"]=="final"])
        check=d.copy()
        check[names]=match[names].to_numpy()
        n+=verify_gain(check,rows[rows["sample"]=="base"])
        n+=verify_gain(historical,rows[rows["sample"]=="historical"])
        report[t]=dict(additions=counts,checks=n,forecasts=len(d),protected=int(d.extended.sum()),
                       base_rows=len(historical),fit_records=len(merged)+len(base))
        print(t,report[t],flush=True)
    if sum(x["forecasts"] for x in report.values())!=59160 or sum(x["protected"] for x in report.values())!=8744:
        raise ValueError("Changed primary tests")
    extra=pd.read_csv(ROOT/"checks/scores.csv")
    more=0
    for t,g in extra.groupby("target"):
        more+=verify_gain(pd.read_parquet(OUT/f"checks/final/{t}.parquet"),g)
    jump=pd.read_csv(ROOT/"jump/paired.csv").assign(scope="other4")
    for t,g in jump.groupby("target"):
        more+=verify_gain(pd.read_parquet(OUT/f"jump/{t}.parquet"),g)
    policies=pd.read_csv(ROOT/"evidence/policies.csv")
    if len(policies)!=48 or policies.duplicated(["target","scale","scope","model","reference"]).any():
        raise ValueError("Incomplete final policy comparisons")
    for t,g in policies.groupby("target"):
        data=pd.read_parquet(OUT/f"final/{t}.parquet")
        key=primary(t)
        full="wide" if t.startswith("t2") else "fixed"
        data["unchanged"]=data["control_"+key]
        data["current_extended"]=data["hold_"+key]
        for label,arm in (("full_extended","hold_"),("full_original","control_")):
            data[label]=np.where(data.sector.eq(SEMI),data.unchanged,data[arm+full])
        more+=verify_gain(data,g)
    meta=dict(hashes=source_hashes(),targets=report,original=len(orig),scores=len(score),supplemental=more)
    if sum(x["checks"] for x in report.values())!=len(score):
        raise ValueError("Missing scores")
    common.atomic_json(ROOT/"verification.json",meta)
    print("verified",meta["hashes"],meta["scores"])


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
