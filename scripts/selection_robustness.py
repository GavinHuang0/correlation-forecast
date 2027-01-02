"""4C. Audit saved predictions on matched subgroups and through omissions. No fitting."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.shock_reference import DATE, H, HISTORY, STORE, TARGETS, META, common, csv

ROOT=HISTORY/"selection/robustness"
SOURCE=STORE/"selection/panel"
REF="current"
BASE="registered"
HALVES=("fold_10","fold_11","fold_12","fold_13")
SPRING=("2025-03-24","2025-04-11")


def omissions(loss,groups):
    """Remove all the rows in each group and recompute the aggregate gain."""
    if len(loss)!=len(groups) or pd.isna(groups).any():
        raise ValueError("Invalid omission groups")
    subtotal=loss.groupby(np.asarray(groups),sort=True).sum()
    if len(subtotal)<2:
        raise ValueError("Cannot omit entire sample")
    other=loss.sum()-subtotal
    return 100*(1-other.div(other[REF],axis=0))


def check(q,t,names):
    h=H[t]
    if (not q.target.eq(t).all() or q.duplicated([DATE,"stock"]).any() or q[META].isna().any().any()
            or q[DATE].nunique()!={1:501,5:485}[h] or not q.groupby(DATE).size().eq(30).all()
            or tuple(q.fold.unique())!=HALVES or not q[DATE].is_monotonic_increasing
            or not q[DATE].min()==pd.Timestamp("2024-07-01") or q.end_date.max()!=pd.Timestamp("2026-06-30")):
        raise ValueError("Unexpected validation window")
    members=q[["stock","sector"]].drop_duplicates()
    if members.stock.nunique()!=30 or len(members)!=30 or not members.groupby("sector").size().eq(6).all():
        raise ValueError("Unbalanced industries")
    if not {BASE,REF,"benchmark"}.issubset(names) or not np.isfinite(q[names]).all().all():
        raise ValueError("Bad candidate values")
    if not q.loc[q.extended,[x for x in names if x!=BASE]].eq(q.loc[q.extended,REF],axis=0).all().all():
        raise ValueError("Candidate changed a protected forecast")
    if not q.loc[q.event|q.post,"extended"].all():
        raise ValueError("Incomplete earnings guard")
    np.testing.assert_allclose(q.actual_correlation,np.tanh(q.actual_fisher_z),rtol=0,atol=1e-12)


def panel(t):
    h=H[t]
    source=SOURCE/f"{t}.parquet"
    industry=STORE/f"industry/{t}.parquet"
    shocks=STORE/f"shocks/checks/{t}.parquet"
    files=[source,industry,shocks]
    q=pd.read_parquet(source)
    names=[k for k in q.columns if k not in META]
    check(q,t,names)
    ref=pd.read_parquet(industry,columns=META+[BASE,"partial_local" if h==1 else "partial"])
    pd.testing.assert_frame_equal(q[META+[BASE]],ref[META+[BASE]],check_exact=True)
    np.testing.assert_allclose(q.benchmark,ref.iloc[:,-1],rtol=0,atol=1e-10)
    prev=pd.read_parquet(shocks,columns=META+["overnight" if h==1 else "prior_only"])
    pd.testing.assert_frame_equal(q[META],prev[META],check_exact=True)
    np.testing.assert_array_equal(q[REF],prev.iloc[:,-1])
    for suffix,fields in [
        (f"jumps/market{h}",["end_date","vix","change","market_move","relative_vol","prior5"]),
        (f"adaptation/stress/market{h}",["episode","observed","jump"]),
        (f"shocks/detection/h{h}",["alert"]),
        ("shocks/features/market",["m_gap"]),
        ("macro/daily",["report","ppi_day"])
    ]:
        path=STORE/(suffix+".parquet")
        info=pd.read_parquet(path,columns=[DATE,*fields])
        keys=[DATE]+[k for k in fields if k in ("jump","end_date")]
        if info.duplicated(DATE).any() or set(q.columns).intersection(fields)-set(keys):
            raise ValueError("Duplicate date or name in "+suffix)
        q=q.merge(info,how="left",on=keys,validate="m:1")
        if q[fields].isna().any().any():
            raise ValueError("Incomplete market history in "+suffix)
        files.append(path)
    q["lag_vix"]=np.exp(q.vix).round(8)
    np.testing.assert_array_equal(q.jump,q.change.ge(.15))
    if not q.observed.all() or (q.loc[q.jump,"episode"]<0).any():
        raise ValueError("Incomplete episode labels")
    return q,names,files


def spring_masks(q):
    """Compare removing forecast origins with removing all overlapping outcomes."""
    lo,hi=SPRING
    origin=q[DATE].between(lo,hi)
    overlap=q[DATE].le(hi)&q.end_date.ge(lo)
    return origin,overlap


def cohorts(q,h):
    spring,overlap=spring_masks(q)
    stress=q.lag_vix.ge(25)
    masks={
        "total":{"all":pd.Series(True,index=q.index)},
        "market":{"stress":stress,"calm":~stress,
                  "jump":q.jump,"nonjump":~q.jump,"jump20":q.change.ge(.2),"extreme":q.change.ge(.25),
                  "drop":q.change.le(-.15),"jump_ex_spring":q.jump&~overlap,
                  "stress_ex_spring":stress&~overlap,"jump_ex_25H1":q.jump&q.fold.ne("fold_11"),
                  "alert":q.alert,"miss":q.jump&~q.alert,"false_alarm":~q.jump&q.alert},
        "vix":{"lt15":q.lag_vix.lt(15),"15_to_25":q.lag_vix.ge(15)&~stress,"ge25":stress},
        "stock_volatility":{"rising":q.relative_vol.gt(0),"flat_falling":q.relative_vol.le(0)},
        "previous_move":{"down":q.market_move.le(-.01),"up":q.market_move.ge(.01),"small":q.market_move.abs().lt(.01)},
        "previous_correlation":{"lt30":q.prior5.lt(.30),"30_to_50":q.prior5.ge(.30)&q.prior5.lt(.50),
                                "ge50":q.prior5.ge(.50)},
        "spy_gap":{"negative":q.m_gap.le(-1),"positive":q.m_gap.ge(1),"small":q.m_gap.abs().lt(1)},
        "event":{"protected":q.extended,"outside":~q.extended,"announcement":q.event,
                 "post":q.post,"other_guard":q.extended&~q.event&~q.post},
        "macro":{"report":q.report.eq(1),"no_report":q.report.eq(0),"ppi":q.ppi_day.eq(1)},
        "period":{"ex_25H1":q.fold.ne("fold_11"),"spring":spring,"ex_spring":~spring,
                  "ex_spring_windows":~overlap,
                  "ex_april7_windows":~(q[DATE].le("2025-04-07")&q.end_date.ge("2025-04-07"))},
    }
    for label,col in (("half","fold"),("sector","sector"),("stock","stock")):
        masks[label]={v:q[col].eq(v) for v in sorted(q[col].unique())}
        masks["omit_"+label]={v:~sel for v,sel in masks[label].items()}
    if h==5:
        masks["offset"]={str(k):q.session.mod(5).eq(k) for k in range(5)}
    for group,parts in masks.items():
        for label,mask in parts.items():
            if mask.any():
                yield group,label,mask


def gain(mse,reference=REF):
    return 100*(1-mse/mse[reference])


def scores(q,err,masklist):
    loss=err**2
    n=loss.columns
    tags=dict(model=n,target=q.target.iat[0],rows=len(q),dates=q[DATE].nunique())
    def stats(mse,bias):
        return dict(gain=gain(mse),vs_registered=gain(mse,BASE),mse=mse,bias=bias,
                    ref_mse=mse[REF],ref_bias=bias[REF])
    summary=pd.DataFrame(dict(**tags,**stats(loss.mean(),err.mean())))
    parts=[]
    for group,part,mask,ndays in masklist:
        mse=loss.loc[mask].mean()
        parts.append(pd.DataFrame(dict(target=tags["target"],model=n,group=group,part=part,dates=ndays,
                                       rows=int(mask.sum()),**stats(mse,err.loc[mask].mean()))))
    segments=pd.concat(parts,ignore_index=True)
    for group in ("sector","stock","half","offset"):
        members=segments[segments.group==group]
        if members.empty:
            continue
        a=members.pivot(index="part",columns="model",values="gain")
        summary[group+"_wins"]=a.gt(1.e-8).sum()
        summary["min_"+group]=a.min()
    for group,col in (("sector","sector"),("stock","stock"),("half","fold"),("date",DATE)):
        kept=omissions(loss,q[col])
        summary["min_omit_"+group]=kept.min()
        summary["max_omit_"+group]=kept.max()
        summary["worst_omit_"+group]=kept.idxmin()
        if group!="date":
            s=segments[segments.group=="omit_"+group].pivot(index="part",columns="model",values="gain")
            np.testing.assert_allclose(s.loc[kept.index,n],kept,rtol=0,atol=1.e-8)
    episodes=[]
    jump_loss=loss[q.jump]
    total=loss.sum()
    jtotal=jump_loss.sum()
    for number,members in q[q.jump].groupby("episode"):
        sub=loss.loc[members.index]
        first,last=members[DATE].min(),members.end_date.max()
        keep=q[DATE].gt(last)|q.end_date.lt(first)
        episodes.append(pd.DataFrame(dict(target=tags["target"],model=n,episode=int(number),first=first,
            last_start=members[DATE].max(),last_end=last,dates=members[DATE].nunique(),
            peak=members.change.max(),mse=sub.mean(),gain=gain(sub.mean()),vs_registered=gain(sub.mean(),BASE),
            omit=gain(total-sub.sum()),other_jumps=gain(jtotal-sub.sum()),omit_windows=gain(loss[keep].sum()))))
    episodes=pd.concat(episodes,ignore_index=True)
    summary["episode_wins"]=episodes.gain.gt(1.e-8).groupby(episodes.model).sum()
    summary["episodes"]=episodes.episode.nunique()
    summary["episode_balanced"]=gain(episodes.groupby("model").mse.mean())
    summary["min_omit_episode"]=episodes.groupby("model").omit.min()
    summary["min_omit_episode_windows"]=episodes.groupby("model").omit_windows.min()
    summary["min_other_jumps"]=episodes.groupby("model").other_jumps.min()
    return segments,episodes,summary.reset_index(drop=True)


def main():
    tables,files,coverage=[],[],{}
    for t in TARGETS:
        q,names,paths=panel(t)
        files.extend(paths)
        masks=[(group,k,sel,q.loc[sel,DATE].nunique()) for group,k,sel in cohorts(q,H[t])]
        pred=q[names]
        for scale,err in [("z",pred.sub(q.actual_fisher_z,axis=0)),
                          ("rho",np.tanh(pred).sub(q.actual_correlation,axis=0))]:
            tables.append(tuple(v.assign(scale=scale) for v in scores(q,err,masks)))
        coverage[t]=dict(rows=len(q),dates=q[DATE].nunique(),models=len(names),protected=int(q.extended.sum()),
                         jumps=q.loc[q.jump,DATE].nunique(),episodes=q.loc[q.jump,"episode"].nunique(),
                         extreme=q.loc[q.change.ge(.25),DATE].nunique(),parts=len(masks))
        print(t,coverage[t],flush=True)
    if sum(d["protected"] for d in coverage.values())!=8744:
        raise ValueError("Unexpected protected observations")
    for name,parts in zip(["segments","episodes","summary"],zip(*tables)):
        path=ROOT/f"{name}.csv"
        table=pd.concat(parts,ignore_index=True)
        if not np.isfinite(table["gain"]).all() or table.loc[table.model==REF,"gain"].abs().max()>1.e-8:
            raise ValueError("Invalid subgroup scores")
        csv(path,table)
        files.append(path)
    common.atomic_json(ROOT/"audit.json",dict(coverage=coverage,
                        files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
