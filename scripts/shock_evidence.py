"""Paired OOS evidence for residual corrections (2A) and score-driven blends (2C)."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_evidence as ev, shock_adjust as adjust, shock_blend as blend
from scripts.shock_reference import ROOT, OUT, STORE, TARGETS, H, DATE, SEMI, META, csv, common


def groups(t,stage):
    if stage=="blend":
        return blend.rules(t)
    menu = dict(adjust.GROUPS)
    if H[t]==5:
        menu["replication"] = [("incumbent","without_early")]
    return menu


def masks(q):
    spring = q[DATE].between("2025-03-24","2025-04-11")
    yield "jump",q.jump
    yield "nonjump",~q.jump
    yield "ex_spring",~spring
    yield "jump_ex_spring",q.jump&~spring
    yield "ex_25H1",q.fold.ne("fold_11")
    yield "jump_ex_25H1",q.jump&q.fold.ne("fold_11")
    yield "unprotected",~q.extended
    yield "protected",q.extended
    yield "large_decline",q.m_gap.le(-1)
    yield "large_increase",q.m_gap.ge(1)
    yield "minor_gap",q.m_gap.abs().lt(1)
    yield "alert",q.alert
    yield "false_alarm",q.alert&~q.jump
    yield "miss",~q.alert&q.jump
    yield "hit",q.alert&q.jump
    for name in q.sector.unique():
        yield name,q.sector.eq(name)
    if q.target.iat[0].startswith("t2"):
        for k in range(5):
            yield "offset_"+str(k),q.session.mod(5).eq(k)


def segments(q,g,scope):
    pairs = [pair for cases in g.values() for pair in cases]
    names = sorted(set(sum(pairs,())))
    a,b = zip(*pairs)
    i,j = [pd.Index(names).get_indexer(vals) for vals in (a,b)]
    tags = dict(scope=scope,target=q.target.iat[0],model=a,reference=b)
    p = q[names].to_numpy()
    by = [(label,m.to_numpy()) for label,m in masks(q) if m.any()]
    events = [(int(no),d.index,d[DATE].min(),d[DATE].max()) for no,d in q[q.jump].groupby("episode")]
    stats,episodes = [],[]
    for scale,err in [("z",p-q.actual_fisher_z.to_numpy()[:,None]),
                      ("rho",np.tanh(p)-q.actual_correlation.to_numpy()[:,None])]:
        loss = err**2
        for label,sel in by:
            mse,bias = loss[sel].mean(0),err[sel].mean(0)
            stats.append(pd.DataFrame(dict(**tags,scale=scale,part=label,rows=sel.sum(),
                  dates=q.loc[sel,DATE].nunique(),gain=100*(1-mse[i]/mse[j]),mse=mse[i],
                  ref_mse=mse[j],bias=bias[i],ref_bias=bias[j])))
        if scale=="z":
            jump = loss[q.jump].sum(0)
            total = loss.sum(0)
            def gain(v):
                return 100*(1-v[i]/v[j])
            for no,ix,first,last in events:
                local = loss[ix].sum(0)
                episodes.append(pd.DataFrame(dict(**tags,episode=no,first=first,last=last,
                    dates=q.loc[ix,DATE].nunique(),gain=gain(local),other_jumps=gain(jump-local),
                    omit=gain(total-local))))
    return pd.concat(stats,ignore_index=True),pd.concat(episodes,ignore_index=True)


def evidence(stage):
    tables,files = [],[]
    for t in TARGETS:
        folder = OUT/stage
        src = folder/f"{t}.parquet"
        stress = STORE/f"adaptation/stress/market{H[t]}.parquet"
        alert = OUT/f"detection/h{H[t]}.parquet"
        market = OUT/"features/market.parquet"
        files.extend([src,stress,alert,market])
        p = pd.read_parquet(src)
        g = groups(t,stage)
        keys = list(set(k for pairs in g.values() for pair in pairs for k in pair))
        if not p.loc[p.extended,keys].eq(p.loc[p.extended,"incumbent"],axis=0).all().all():
            raise ValueError("Different protected forecasts")
        for path,cols in [(stress,["jump","episode"]),(alert,["alert"]),(market,["m_gap"])]:
            info = pd.read_parquet(path,columns=[DATE,*cols])
            if "jump" in cols:
                info = info.rename(columns={"jump":"observed_jump"})
            p = p.merge(info,on=DATE,how="left",validate="m:1")
        if not p.jump.equals(p.observed_jump) or p[["episode","m_gap","alert"]].isna().any().any():
            raise ValueError("Inconsistent event panel")
        scopes = {"all":p.sector.notna(),"other4":p.sector.ne(SEMI)}
        if stage=="adjust":
            scopes["semi"] = p.sector.eq(SEMI)
        for scope,mask in scopes.items():
            q = p.loc[mask].reset_index(drop=True)
            scores,metrics = ev.evaluate(q,g,"final")
            parts,episodes = segments(q,g,scope)
            tables.append((scores.assign(scope=scope),metrics.assign(scope=scope,mse=metrics.rmse**2),
                           parts,episodes))
        print(stage,t,len(keys),flush=True)
    for key,frames in zip(["scores","metrics","segments","episodes"],zip(*tables)):
        path = ROOT/f"{stage}/{key}.csv"
        csv(path,pd.concat(frames,ignore_index=True))
        files.append(path)
    common.atomic_json(ROOT/f"{stage}/evidence.json",
                       dict(files={k.as_posix():common.sha256_file(k) for k in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        for stage in ("adjust","blend"):
            evidence(stage)
