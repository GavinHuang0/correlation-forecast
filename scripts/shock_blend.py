"""Experiment 2C. Apply the risk rules to completed forecasts in Fisher-z space."""
import numpy as np
import pandas as pd
from scripts.shock_reference import (ROOT, OUT, STORE, TARGETS, H, DATE, META, SEMI, primary,
                                     csv, common, reference, audit)


def ramp(rank):
    if not np.isfinite(rank).all() or not rank.between(0.,1.).all():
        raise ValueError("Invalid prior rank")
    return .5*((rank-.70)/.30).clip(0.,1.)


def gates(h):
    scores = pd.read_parquet(OUT/f"detection/h{h}.parquet")
    features = pd.read_parquet(OUT/"features/market.parquet",columns=[DATE,"m_gap"])
    risk = scores.merge(features,on=DATE,how="left",validate="1:1").set_index(DATE)
    if risk.isna().any().any() or not risk.index.is_monotonic_increasing:
        raise ValueError("Missing scores")
    w = pd.DataFrame(index=risk.index)
    w["dynamic"] = ramp(risk["rank"])
    w["switch"] = .5*risk.alert
    w["static"] = .075  # Expected dynamic weight under uniform ranks.
    w["quarter"] = .25
    w["half"] = .50
    w["full"] = 1.
    for name in ["lag","recent","simple","night","gap","abs","old_pre","old_price"]:
        w[name] = ramp(risk["rank_"+name])
    w["down"] = .5*((-risk.m_gap-.5)/1.0).clip(0.,1.)
    if not ((w>=0)&(w<=1)).all().all():
        raise ValueError("Invalid weight")
    return w


def rules(t):
    horizons = ["long"] if H[t]==1 else ["long","short"]
    g = {"primary":[("dynamic_long","incumbent")],
         "timing":[("dynamic_long","static_long"),("dynamic_long","quarter_long"),
                   ("dynamic_long","simple_long"),("dynamic_long","abs_long")],
         "joint":[("joint_long","incumbent"),("joint_long","dynamic_long"),("joint_long","adjust_only")]}
    for age in horizons:
        for label,keys in [("fixed",["static","quarter","half","full"]),
                           ("alternatives",["switch","lag","recent","simple","night","gap",
                                           "abs","old_pre","old_price","down"])]:
            g[age+"_"+label] = [(name+"_"+age,"incumbent") for name in keys]
    if H[t]==5:
        g["history"] = [("dynamic_short","incumbent")]+[(k+"_long",k+"_short")
                                      for k in ["dynamic","switch","static","quarter","full","night","abs","down"]]
        g["timing_short"] = [("dynamic_short","static_short"),("dynamic_short","quarter_short")]
    g["mixture"] = [("dynamic_long","half_long"),("joint_long","joint_half"),("joint_long","joint_quarter"),
                    ("joint_half","incumbent"),("joint_half","half_long"),
                    ("joint_half","adjust_only"),("joint_quarter","incumbent"),
                    ("tilt","incumbent"),("tilt","quarter_long")]
    return g


def combine(t,w):
    d = reference(t)
    p = d[META].copy()
    p["incumbent"] = d["control_"+primary(t)]
    eligible = ~p.extended & p.sector.ne(SEMI)
    alternatives = {"long":"hold_fixed" if H[t]==1 else "hold_wide"}
    if H[t]==5:
        alternatives["short"] = "control_wide"
    if not pd.DatetimeIndex(d[DATE].unique()).equals(w.index):
        raise ValueError("Incorrect gate dates")
    for age,col in alternatives.items():
        if not d.loc[p.extended,col].equals(p.loc[p.extended,"incumbent"]):
            raise ValueError("Different earnings forecast")
        gap = (d[col]-p.incumbent).where(eligible,0.)
        for key in w.columns:
            p[key+"_"+age] = p.incumbent+p[DATE].map(w[key])*gap
    adj = pd.read_parquet(OUT/f"adjust/{t}.parquet")
    pd.testing.assert_frame_equal(adj[META+["incumbent"]],p[META+["incumbent"]],check_exact=True)
    shift = (adj.combined-adj.incumbent).where(eligible,0.)
    p["adjust_only"] = p.incumbent+shift
    p["joint_long"] = p.dynamic_long+shift
    p["joint_half"] = p.half_long+shift
    p["joint_quarter"] = p.quarter_long+shift
    p["tilt"] = p.quarter_long+.5*(p.dynamic_long-p.incumbent)
    names = [k for k in p if k not in META]
    if not p.loc[~eligible,names].eq(p.loc[~eligible,"incumbent"],axis=0).all().all():
        raise ValueError("A frozen forecast changed")
    return p


def main():
    files,rows = [OUT/"features/market.parquet"],[]
    for h in [1,5]:
        w = gates(h)
        path = ROOT/f"blend/h{h}_weights.csv"
        csv(path,w.reset_index())
        files.extend([path,OUT/f"detection/h{h}.parquet"])
        for t in [x for x in TARGETS if H[x]==h]:
            p = combine(t,w)
            pred = OUT/f"blend/{t}.parquet"
            common.atomic_parquet(pred,p)
            files.extend([pred,STORE/f"extension/final/{t}.parquet",OUT/f"adjust/{t}.parquet"])
            print(t,len(p),len(p.columns),flush=True)
        obs = p.drop_duplicates(DATE).set_index(DATE)
        for name,mask in {"all":obs.jump.notna(),"jump":obs.jump,"nonjump":~obs.jump,
                          "spring":obs.index.to_series().between("2025-03-24","2025-04-11")}.items():
            for gate,x in w.loc[mask].items():
                rows.append(dict(horizon=h,period=name,gate=gate,dates=len(x),active=x.gt(0).sum(),
                                 mean=x.mean(),maximum=x.max()))
    path = ROOT/"blend/weights.csv"
    csv(path,rows)
    audit("blend",files+[path])


if __name__=="__main__":
    main()
