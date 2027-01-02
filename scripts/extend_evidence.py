"""Paired comparisons of training depth, feature breadth and semiconductor eligibility."""
from functools import lru_cache
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_evidence as ev
from scripts.extend_replay import ind,ft,ROOT,OUT,DATE,INDEX,csv,common,joint,model_tags,cases,primary,SEMI


def comparisons(t,tags):
    result={}
    key=primary(t) if primary(t) in tags else "native"
    for tag in tags:
        ref="control_"+tag
        result[tag+"_length"]=[(c+"_"+tag,ref) for c in ("short","warm","four")]
        result[tag+"_hold"]=[("hold_"+tag,ref)]
        result[tag+"_semis"]=[("all_"+tag,ref),("all_"+tag,"four_"+tag)]
        if t.endswith("loo"):
            result[tag+"_semis"]+=[("plus_"+tag,"all_"+tag),("plus_"+tag,ref)]
        result[tag+"_source"]=[("four_"+tag,"warm_"+tag),("warm_"+tag,"short_"+tag)]
        if tag!=key:
            result[tag+"_vs_incumbent"]=[(case+"_"+tag,"control_"+key)
                                           for case in ("control","hold","four","all")]
    return result


def masks(x):
    observed=x.observed if "observed" in x else x[DATE].notna()
    yield "market","jump",x.jump & observed
    yield "market","nonjump",~x.jump & observed
    yield "omit","2025H1",x.fold.ne("fold_11")
    yield "omit","2020",x[DATE].ge("2021-01-01")
    yield "omit","2020_2025H1",x[DATE].ge("2021-01-01") & x.fold.ne("fold_11")
    yield "date","before2024H2",x[DATE].lt("2024-07-01")
    yield "date","2020H1",x.fold.eq("fold_01")
    yield "date","2022",x[DATE].dt.year.eq(2022)
    if "extended" in x:
        yield "calendar","ordinary",~x.extended
        yield "calendar","protected",x.extended
    for s in sorted(x.sector.unique()):
        yield "sector",s,x.sector.eq(s)
    if x.target.iat[0].startswith("t2"):
        for k in range(5):
            yield "offset",str(k),x.session.mod(5).eq(k)


def subgroups(p,pairs,meta):
    cols=sorted({k for pair in pairs for k in pair})
    names,refs=zip(*pairs)
    i,j=[pd.Index(cols).get_indexer(a) for a in (names,refs)]
    filters=[(group,name,b.to_numpy()) for group,name,b in masks(p) if b.any()]
    rows=[]
    for scale in ("z","rho"):
        preds=p[cols].to_numpy()
        err=(preds-p.actual_fisher_z.to_numpy()[:,None] if scale=="z" else
             np.tanh(preds)-p.actual_correlation.to_numpy()[:,None])
        for group,key,mask in filters:
            mse=(err[mask]**2).mean(0)
            bias=err[mask].mean(0)
            rows.append(pd.DataFrame(dict(**meta,group=group,value=key,scale=scale,rows=mask.sum(),
                        dates=p.loc[mask,DATE].nunique(),model=names,reference=refs,
                        gain=100*(1-mse[i]/mse[j]),mse=mse[i],reference_mse=mse[j],
                        bias=bias[i],reference_bias=bias[j])))
    return pd.concat(rows,ignore_index=True)


@lru_cache(maxsize=4)
def sparse_weights(sizes,block):
    """A very short half (notably 2022 H1) is retained intact rather than discarded."""
    from scripts.earnings_calendar_experiment import run_final_comparison
    rng=np.random.default_rng(1729)
    w=np.zeros((2000,sum(sizes)))
    for row in w:
        offset=0
        for n in sizes:
            ix=run_final_comparison.moving_block_positions(n,block_sessions=min(n,block),rng=rng)
            row[offset:offset+n]=np.bincount(ix,minlength=n)
            offset+=n
    return w


def score_table(p,groups,stage):
    sizes=tuple(p.groupby("fold").forecast_date.nunique())
    if min(sizes)>=20:
        return ev.evaluate(p,groups,stage)
    names=sorted({k for pairs in groups.values() for pair in pairs for k in pair})
    results,summary=[],[]
    for scale in ("z","rho"):
        err=(p[names].sub(p.actual_fisher_z,axis=0) if scale=="z" else
             np.tanh(p[names]).sub(p.actual_correlation,axis=0))
        daily=err.pow(2).groupby([p.fold,p.forecast_date]).sum()
        halves=daily.groupby(level=0).sum()
        meta=dict(target=p.target.iat[0],sample=stage,scale=scale,rows=len(p),dates=sum(sizes))
        summary.append(pd.DataFrame(dict(**meta,model=names,bias=err.mean().values,
                         mae=err.abs().mean().values,rmse=np.sqrt(err.pow(2).mean()).values)))
        draws=[sparse_weights(sizes,k)@daily.to_numpy() for k in (10,20)]
        for family,pairs in groups.items():
            models,refs=zip(*pairs)
            a,b=daily.columns.get_indexer(models),daily.columns.get_indexer(refs)
            def gain(x):
                return 100*(1-x[...,a]/x[...,b])
            point=gain(daily.sum().to_numpy())
            lo,hi=np.percentile(gain(draws[0]),[2.5,97.5],axis=0)
            l20,h20=np.percentile(gain(draws[1]),[2.5,97.5],axis=0)
            sl,sh=ev.simultaneous(point,gain(draws[0]))
            folds=gain(halves.to_numpy())
            results.append(pd.DataFrame(dict(**meta,family=family,model=models,reference=refs,
                           gain=point,lo=lo,hi=hi,lo20=l20,hi20=h20,sim_lo=sl,sim_hi=sh,
                           wins=(folds>1e-9).sum(0),**dict(zip(halves.index,folds)))))
    return pd.concat(results,ignore_index=True),pd.concat(summary,ignore_index=True)


def evaluate(t,stage,d,g):
    pairs=[pair for comp in g.values() for pair in comp]
    sections={"all":d.sector.notna(),"other4":d.sector.ne(SEMI),"semi":d.sector.eq(SEMI)}
    for scope,mask in sections.items():
        p=d[mask].copy().reset_index(drop=True)
        if p.duplicated(INDEX).any() or p.stock.nunique()!=dict(all=30,other4=24,semi=6)[scope]:
            raise ValueError("Invalid evaluation universe")
        scores,summary=score_table(p,g,stage)
        summary["mse"]=summary.rmse.pow(2)
        segments=subgroups(p,pairs,dict(target=t,sample=stage,scope=scope))
        yield scores.assign(scope=scope),summary.assign(scope=scope),segments


def run():
    records=[]
    inputs=[]
    for t in ind.TARGETS:
        path=OUT/f"final/{t}.parquet"
        data=pd.read_parquet(path)
        early=joint(t)
        h=ind.cal.HORIZONS[t]
        market=ft.OUT/f"adaptation/stress/market{h}.parquet"
        early=early.merge(pd.read_parquet(market),on=DATE,how="left",validate="m:1")
        if early.observed.isna().any():
            raise ValueError("Calendar gap in stress overlay")
        records.extend(evaluate(t,"historical",early,comparisons(t,[k for k in model_tags(t) if k!="fixed"])))
        for stage in ("base","final"):
            d=data.copy()
            if stage=="base":
                keys=[k[5:] for k in d if k.startswith("base_")]
                d[keys]=d[["base_"+k for k in keys]].to_numpy()
            records.extend(evaluate(t,stage,d,comparisons(t,model_tags(t))))
        inputs.extend([market,path,OUT/f"control/{t}.parquet",OUT/f"extended/{t}.parquet"])
        print(t,len(early),len(data),flush=True)
    for key,parts in zip(("scores","metrics","segments"),zip(*records)):
        path=ROOT/f"evidence/{key}.csv"
        table=pd.concat(parts,ignore_index=True)
        csv(path,table)
        inputs.append(path)
        if key=="scores":
            select=table.query("sample=='final' and scale=='z' and scope=='other4' and model.str.startswith('four_')",engine="python")
            print(select[["target","model","reference","gain","lo","hi","wins"]].round(3).to_string(index=False))
    common.atomic_json(ROOT/"evidence/audit.json",dict(files={x.as_posix():common.sha256_file(x) for x in inputs}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
