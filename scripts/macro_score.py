"""Paired evidence, announcement-date omissions and stability for experiments 3B–D."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_evidence as ev
from scripts.macro_stock import DATE,H,TARGETS,META,csv,OUT,ROOT,common,SOURCES

def comparisons():
    def vs(s):
        return [(k,"current") for k in s.split()]
    return {
        "principal":vs("numerical interact")+[("interact","numerical")],
        "components":vs("signed size pooled cpi_only ppi_only jobs_only bls_only fed_only"),
        "price":vs("calendar prices price_change complete full_change interaction_only stock_response stock_combined")+
            [("complete","prices"),("stock_combined","interact")],
        "sources":[(k+s,"current") for k in SOURCES[1:] for s in ("","_int")],
        "robustness":vs("carry3 carry3_int carry5 carry5_int later later_int")+
            [("numerical","lag_one"),("numerical","strict"),("numerical","no_fed")],
        "market":vs("level_surprise level_interact level_response_add level_release tail_surprise tail_interact tail_response_add tail_release"),
        "severity":vs("gate_base gate_surprise gate_interact gate_response gate_response_add")+
            [("gate_surprise","gate_base"),("gate_interact","gate_base"),("gate_response_add","gate_response")]
    }


def cohorts(q):
    event=q.report.eq(1)
    yield "report",event
    yield "known",q.known.eq(1)
    yield "outside",~event
    yield "jump",q.jump
    yield "ordinary",~q.jump
    yield "report_jump",event&q.jump
    yield "report_ordinary",event&~q.jump
    yield "ex_spring",~q[DATE].between("2025-03-24","2025-04-11")
    yield "ex_25H1",q.fold.ne("fold_11")
    yield "ex_april4",q[DATE].ne("2025-04-04")
    yield "from25",q.fold.ne("fold_10")
    yield "protected",q.extended
    yield "unprotected",~q.extended
    yield "same_day",q.same_day.eq(1)
    yield "large",q[["cpi_abs","ppi_abs","jobs_abs","fed_abs"]].max(axis=1).ge(1)
    for k in ("jobs","cpi","ppi","fed"):
        yield k,q[k+"_day"].eq(1)
    for s in q.sector.unique():
        yield s,q.sector.eq(s)
    if H[q.target.iat[0]]==5:
        for k in range(5):
            yield "offset_"+str(k),q.session.mod(5).eq(k)


def detail(d,groups):
    pairs=sum(groups.values(),[])
    model,ref=zip(*pairs)
    names=pd.Index(sorted(set(model)|set(ref)))
    if set(names)!=set(d.columns)-set(META): raise ValueError("Unscored model")
    a,b=names.get_indexer(model),names.get_indexer(ref)
    d=d.merge(pd.read_parquet(OUT/"daily.parquet"),on=DATE,how="left",validate="m:1")
    if not d.report.notna().all(): raise ValueError("Missing release flags")
    pred=d[names].to_numpy()
    sub,events=[],[]
    for scale,err in (("z",pred-d.actual_fisher_z.to_numpy()[:,None]),
                      ("rho",np.tanh(pred)-d.actual_correlation.to_numpy()[:,None])):
        loss=err*err
        total=loss.sum(0)
        meta=dict(target=d.target.iat[0],model=model,reference=ref,scale=scale)
        def gain(part):
            return 100*(1-part[a]/part[b])
        for label,sel in cohorts(d):
            if not sel.any(): continue
            mask=sel.to_numpy()
            mse=loss[mask].mean(0)
            bias=err[mask].mean(0)
            sub.append(pd.DataFrame(dict(**meta,part=label,rows=mask.sum(),dates=d.loc[sel,DATE].nunique(),
                gain=gain(mse),mse=mse[a],ref_mse=mse[b],bias=bias[a],ref_bias=bias[b])))
        if scale=="z":
            for day,block in d[d.report.eq(1)].groupby(DATE):
                each=loss[block.index].sum(0)
                kinds=[k for k in ("cpi","ppi","jobs","fed") if block[k+"_day"].iat[0]]
                events.append(pd.DataFrame(dict(**meta,date=day,kind="+".join(kinds),
                    jump=block.jump.iat[0],gain=gain(each),omit=gain(total-each))))
    return pd.concat(sub,ignore_index=True),pd.concat(events,ignore_index=True)


def main():
    files=[OUT/"daily.parquet"]
    rows=[]
    for t in TARGETS:
        path=OUT/f"stock/{t}.parquet"
        d=pd.read_parquet(path)
        g=comparisons()
        scores,metrics=ev.evaluate(d,g,"final")
        segments,events=detail(d,g)
        rows.append((scores,metrics.assign(mse=metrics.rmse**2),segments,events))
        files.append(path)
        print(t,len(d),len(scores),flush=True)
    for f,parts in zip(["scores","metrics","segments","omissions"],zip(*rows)):
        path=ROOT/f"stock/{f}.csv"
        csv(path,pd.concat(parts,ignore_index=True))
        files.append(path)
    common.atomic_json(ROOT/"stock/evidence.json",dict(files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
