"""Exploratory controls for timing vs allocation and for reusing SPY in the penalty."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev
from scripts.shock_reference import OUT, ROOT, STORE, TARGETS, DATE, H, META, SEMI, csv, audit, common
from scripts.shock_adjust import datasets, adjustment
from scripts.shock_blend import ramp
from scripts.shock_evidence import segments

GROUPS = {
    "timing":[("dynamic_long",name) for name in ("equal_ex_post","tenth","lagged_mean","stale","lag_long")],
    "placebo":[(name,"incumbent") for name in ("equal_ex_post","tenth","lagged_mean","stale")],
    "allocation":[("dynamic_long","incumbent"),("lag_long","incumbent")],
    "gap":[("repeat_gap","incumbent"),("last_gap","incumbent"),("last_gap","repeat_gap")],
    "combined":[("overnight","incumbent")]+[(name,ref) for name in ("both","fixed25","fixed50","prior_only")
                for ref in ("incumbent","overnight")]+[("both",ref) for ref in ("fixed25","fixed50","prior_only")]
}


def control_weights(signal):
    """Only the ex-post constant uses information about later assignments. Diagnostic only."""
    v = signal.dropna(subset=["rank"]).set_index(DATE)
    w = ramp(v["rank"])
    out = pd.DataFrame({"dynamic":w,"tenth":.1,"lagged_mean":w.shift(1).rolling(42).mean(),
                        "stale":w.shift(20)})
    out = out.loc["2024-07-01":].copy()
    out["equal_ex_post"] = out.dynamic.mean()
    if out.isna().any().any():
        raise ValueError("Insufficient gate history")
    return out


def models(t, m, s):
    x = pd.read_parquet(OUT/f"adjust/{t}.parquet")
    b = pd.read_parquet(OUT/f"blend/{t}.parquet")
    pd.testing.assert_frame_equal(x[META+["incumbent"]],b[META+["incumbent"]])
    d = b[META+["incumbent","dynamic_long","lag_long"]].copy()
    w = control_weights(pd.read_parquet(OUT/f"detection/full{H[t]}.parquet"))
    gap = b.full_long-b.incumbent
    for rule in w:
        pred = b.incumbent+d[DATE].map(w[rule])*gap
        if rule=="dynamic":
            np.testing.assert_allclose(pred,d.dynamic_long,rtol=0,atol=1e-12)
        else:
            d[rule] = pred
    # Test whether carrying the old 08:30 values into the extra gap columns alone explains the gain.
    dup = m.assign(m_gap=m.m_early,m_abs=m.m_early.abs())
    copy,_,_ = adjustment(t,dup,s)
    d["repeat_gap"] = copy.last_gap
    d["last_gap"] = x.last_gap
    d["overnight"] = x.combined
    for name,arm in [("both","dynamic_long"),("fixed25","quarter_long"),
                     ("fixed50","half_long"),("prior_only","lag_long")]:
        d[name] = b[arm]+(x.combined-b.incumbent)
        d.loc[d.sector.eq(SEMI),name] = x.loc[d.sector.eq(SEMI),"combined"]
    # All 30 receive 2A. As in the primary 2C analysis, only the 24 can switch histories.
    mask = d.sector.ne(SEMI)
    np.testing.assert_allclose(d.loc[mask,"both"],b.loc[mask,"joint_long"],atol=1e-12,rtol=0)
    for col in ["both","fixed25","fixed50","prior_only"]:
        np.testing.assert_array_equal(d.loc[~mask,col],x.loc[~mask,"combined"])
    if not d.loc[d.extended,d.columns.difference(META)].eq(d.loc[d.extended,"incumbent"],axis=0).all().all():
        raise ValueError("Unprotected earnings")
    return d


def main():
    paths = [OUT/"features/market.parquet",OUT/"features/stocks.parquet"]
    m,s = datasets()
    records,detail,events = [],[],[]
    for t in TARGETS:
        d = models(t,m,s)
        path = OUT/f"checks/{t}.parquet"
        common.atomic_parquet(path,d)
        paths.extend([path,OUT/f"adjust/{t}.parquet",OUT/f"blend/{t}.parquet",
                      OUT/f"detection/full{H[t]}.parquet",OUT/f"reference/{t}.parquet",
                      OUT/f"detection/h{H[t]}.parquet",OUT/"features/market.parquet",
                      STORE/f"adaptation/stress/market{H[t]}.parquet", STORE/f"jumps/market{H[t]}.parquet",
                      STORE/"jumps/response.parquet", STORE/f"extension/final/{t}.parquet"])
        for f,k in [(OUT/f"detection/h{H[t]}.parquet","alert"),
                    (OUT/"features/market.parquet","m_gap"),
                    (STORE/f"adaptation/stress/market{H[t]}.parquet","episode")]:
            d = d.merge(pd.read_parquet(f,columns=[DATE,k]),on=DATE,how="left",validate="m:1")
        for scope,q in (("all",d),("other4",d[d.sector.ne(SEMI)])):
            scores,_ = ev.evaluate(q,GROUPS,"final")
            parts,episodes = segments(q.reset_index(drop=True),GROUPS,scope)
            detail.append(parts)
            events.append(episodes)
            for key,sel in {"all_dates":q.jump.notna(),"jump":q.jump,"nonjump":~q.jump,
                            "ex_25H1":q.fold.ne("fold_11"),
                            "ex_spring":~q[DATE].between("2025-03-24","2025-04-11")}.items():
                names = sorted(set(scores.model)|set(scores.reference))
                subset = q.loc[sel]
                pred = subset[names]
                loss = (pred.sub(subset.actual_fisher_z,axis=0)**2).mean()
                raw = (np.tanh(pred).sub(subset.actual_correlation,axis=0)**2).mean()
                def gains(v):
                    return 100*(1-scores.model.map(v)/scores.reference.map(v))
                scores[key] = gains(loss).where(scores.scale=="z",gains(raw))
            np.testing.assert_allclose(scores.gain,scores.all_dates,atol=1e-9,rtol=0)
            records.append(scores.assign(scope=scope))
    path = ROOT/"checks/scores.csv"
    df = pd.concat(records,ignore_index=True)
    csv(path,df)
    for name,tables in [("segments",detail),("episodes",events)]:
        f = ROOT/f"checks/{name}.csv"
        csv(f,pd.concat(tables,ignore_index=True))
        paths.append(f)
    audit("checks",paths+[path])
    print("Validated",len(df),"comparisons.")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
