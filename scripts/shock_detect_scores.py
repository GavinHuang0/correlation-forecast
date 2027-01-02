"""Score morning warnings once per forecast date, preserving overlapping episodes."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts import forecast_evidence as ev, jump_evidence as prior
from scripts.shock_detect import ROOT, OUT, DATE, SUFFIX, jt


def episodes(d,one,h):
    hits=d[d.event]
    ids=hits.session.diff().gt(h).cumsum()+1
    cases=[]
    for k,block in hits.groupby(ids):
        start,end=block[DATE].min(),block.end_date.max()
        daily=one.loc[one.event & one[DATE].between(start,end)]
        early=block.index[(block[DATE]<daily[DATE].min())&(block.end_date>=daily[DATE].min())]
        cases.append((block.index,early,dict(horizon=h,episode=k,start=start,end=end,origins=len(block),
                     first_daily=daily[DATE].min(),lead_possible=int(len(early)>0))))
    return cases


def summary(h,d,one):
    metrics,detail,segments=[],[],[]
    cases=episodes(d,one,h)
    masks={"full":d.event.notna(),"omit_2025H1":d.fold.ne(11),"omit_spring":~d[DATE].between("2025-03-24","2025-04-11")}
    masks.update({f"fold_{f}":d.fold.eq(f) for f in sorted(d.fold.unique())})
    if h==5:
        masks.update({f"offset_{k}":d.session.mod(5).eq(k) for k in range(5)})
    for name,suf in {**SUFFIX,"abs":"_abs"}.items():
        flag=d["alert"+suf]
        rank=d["rank"+suf]
        p=d["p"+suf] if name!="abs" else pd.Series(np.nan,index=d.index)
        rows=[]
        for hit,leads,info in cases:
            rows.append(dict(**info,model=name,any_hit=int(flag.loc[hit].any()),first=int(flag.loc[hit[0]]),
                             strictly_early=int(flag.loc[leads].any()),first_probability=p.loc[hit[0]],
                             first_rank=rank.loc[hit[0]]))
        detail.extend(rows)
        for sample,ok in masks.items():
            label=d.event[ok].astype(int)
            f=flag[ok]
            row=dict(horizon=h,model=name,sample=sample,dates=ok.sum(),jumps=label.sum(),rate=label.mean(),
                     predicted=p[ok].mean(),brier=((p[ok]-label)**2).mean(),
                     **prior.alerts(label,f))
            if label.nunique()==2:
                row["rank_auc"]=roc_auc_score(label,rank[ok])
                row["rank_ap"]=average_precision_score(label,rank[ok])
                if name!="abs":
                    row["auc"]=roc_auc_score(label,p[ok])
                    row["ap"]=average_precision_score(label,p[ok])
            if sample=="full":
                aggregate=pd.DataFrame(rows)[["first","any_hit","lead_possible","strictly_early"]].sum()
                metrics.append(dict(**row,episodes=len(rows),**aggregate.to_dict()))
            segments.append(row)
    return metrics,detail,segments


def compare(h,d):
    pairs=[("primary","lag"),("primary","simple"),("primary","rate"),("primary","recent"),
           ("primary","old_price"),("primary","old_pre"),("primary","night"),("night","recent"),
           ("gap","recent"),("night","gap"),("lag","recent"),("lag","rate"),("long_logit","old_logit"),
           ("night_logit","old_prelogit"),("long_tail","old_price"),("night_tail","old_pre")]
    loss=pd.DataFrame({m:(d["p"+s]-d.event.astype(int))**2 for m,s in SUFFIX.items()})
    i,j=[loss.columns.get_indexer(a) for a in zip(*pairs)]
    def gain(x):
        return 100*(1-x[...,i]/x[...,j])
    sizes=tuple(d.groupby("fold").size())
    point=gain(loss.sum().to_numpy())
    boot=gain(ev.weights(sizes)@loss.to_numpy())
    long=gain(ev.weights(sizes,20)@loss.to_numpy())
    low,high=np.percentile(boot,[2.5,97.5],axis=0)
    l20,h20=np.percentile(long,[2.5,97.5],axis=0)
    sl,sh=ev.simultaneous(point,boot)
    halves=gain(loss.groupby(d.fold).sum().to_numpy())
    return pd.DataFrame(dict(horizon=h,model=loss.columns[i],reference=loss.columns[j],gain=point,
                        lo=low,hi=high,lo20=l20,hi20=h20,sim_lo=sl,sim_hi=sh,wins=(halves>0).sum(axis=0),
                        omit2025H1=gain(loss.loc[d.fold.ne(11)].sum().to_numpy()),
                        omit_spring=gain(loss.loc[~d[DATE].between("2025-03-24","2025-04-11")].sum().to_numpy())))


def main():
    metrics,detail,segments,paired=[],[],[],[]
    for h in (1,5):
        z=pd.read_parquet(OUT/f"labels{h}.parquet")
        d=z.merge(pd.read_parquet(OUT/f"h{h}.parquet"),on=DATE,how="left",validate="1:1")
        if h==1:
            one=d
        m,e,s=summary(h,d,one)
        metrics.extend(m)
        detail.extend(e)
        segments.extend(s)
        paired.append(compare(h,d))
        print(pd.DataFrame(m)[["model","brier","auc","rank_auc","hits","false_alarms","first",
                              "strictly_early","lead_possible","episodes"]].round(5).to_string(index=False))
    files=[]
    for name,rows in [("metrics",metrics),("episodes",detail),("segments",segments),("paired",pd.concat(paired))]:
        path=ROOT/f"{name}.csv"
        jt.csv(path,rows)
        files.append(path)
    jt.common.atomic_json(ROOT/"audit.json",dict(files={p.as_posix():jt.common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
