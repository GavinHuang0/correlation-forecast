"""Five-session exploratory attribution for the full predictor comparison."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.extend_replay import CAL,OUT,ROOT,ft,ind,common,joint,SEMI,DATE,csv
from scripts import forecast_evidence as ev

KEYS=("control_native","control_wide","hold_native","hold_wide","all_native","all_wide")
PHASES=("raw","protected","calibrated","residual","repeated","final")


def trace(t):
    d=joint(t)
    df,x=CAL.features(t)
    pr=pd.read_parquet(OUT/f"final/{t}.parquet")
    raw=CAL._align(df,d,list(KEYS))
    levels,_=ind.calibrate(t,df,x,raw,ind.adaptive.market())
    p=ind.profile.baseline(t)
    z=raw[df.fold.isin(CAL.TEST)].reset_index(drop=True)
    days=ind.market_days(5)
    fields=days.set_index(DATE)[["vix","vix_change","market_move","market_abs"]]
    work=p.join(fields.rename(columns={"vix_change":"vix_jump"}),on=DATE,validate="m:1")
    sessions=CAL.cal.sessions()
    pos=sessions.get_indexer(p[DATE].iloc[::30])
    ends=sessions.get_indexer(p.end_date.iloc[::30])
    sector=pd.factorize(p.sector.iloc[:30])[0]
    ok=(~p.extended).to_numpy().reshape(-1,30)
    steps={}
    for name in KEYS:
        arm=levels[name].where(~p.extended,p.baseline)
        if name.startswith("hold_"):
            control="control_"+name.split("_",1)[1]
            arm=arm.where(p.sector.ne(SEMI),levels[control].where(~p.extended,p.baseline))
        r=work.assign(baseline=arm)
        err=(r.actual_fisher_z-arm).to_numpy().reshape(-1,30)
        rev=ind.updates.reversal(pos,ends,err,ok,sector)[0][0].ravel()
        local=ind.residuals.add_compact(r)[0].compact
        r["combined"]=arm+.75*(local-arm+rev)
        r["corrected"]=ind.residuals.repeated(r,"combined")[0]
        full=r.corrected+ind.early_adjustment(days,r)
        parts=[z[name],z[name].where(~p.extended,p.baseline),arm,r.combined,r.corrected,full]
        for stage,example in zip(PHASES,parts):
            steps[stage+"_"+name]=example
    hist=p[ind.META].join(pd.DataFrame(steps))
    a=hist[hist.fold.isin(ind.WINDOWS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[ind.META],pr[ind.META])
    a["jump"]=pr.jump
    market=ft.OUT/"adaptation/stress/market5.parquet"
    episode=pd.read_parquet(market,columns=[DATE,"episode","jump"]).rename(columns={"jump":"stress_jump"})
    a=a.merge(episode,on=DATE,how="left",validate="m:1")
    if not a.stress_jump.equals(a.jump) or not a.loc[a.jump,"episode"].gt(0).all():
        raise ValueError("Unexpected event overlap")
    a.loc[~a.jump,"episode"]=0
    a=a.loc[a.sector.ne(SEMI)].reset_index(drop=True)
    check=pr[pr.sector!=SEMI]
    for name in KEYS:
        np.testing.assert_allclose(a["final_"+name],check[name],rtol=0,atol=1e-10)
    return a


def analyze(t,d):
    episodes=sorted(d.loc[d.jump,"episode"].unique())
    mask={"all":d[DATE].notna(),"jump":d.jump,"other":~d.jump,"jump_ex2025H1":d.jump&d.fold.ne("fold_11"),
          "jump_ex_spring":d.jump&~d[DATE].between("2025-03-24","2025-04-11")}
    mask.update({f"omit_{int(e)}":d.jump&d.episode.ne(e) for e in episodes})
    mask.update({f"episode_{int(e)}":d.episode.eq(e) for e in episodes})
    rows=[]
    pairs=[("hold_native","control_native"),("hold_wide","control_wide"),
           ("control_wide","control_native"),("hold_wide","control_native"),
           ("all_wide","control_native")]
    for phase in PHASES:
        values=d[[phase+"_"+k for k in KEYS]].set_axis(KEYS,axis=1)
        for scale in ("z","rho"):
            err=values.sub(d.actual_fisher_z,axis=0) if scale=="z" else np.tanh(values).sub(d.actual_correlation,axis=0)
            for label,keep in mask.items():
                mse=err.loc[keep].pow(2).mean()
                bias=err.loc[keep].mean()
                for model,ref in pairs:
                    rows.append(dict(target=t,phase=phase,scale=scale,period=label,dates=int(keep.sum()/24),
                            model=model,reference=ref,mse=mse[model],ref_mse=mse[ref],gain=100*(1-mse[model]/mse[ref]),
                            bias=bias[model],ref_bias=bias[ref]))
    g={"end_to_end":[(s+"_hold_wide","final_control_native") for s in PHASES[1:]]}
    return pd.DataFrame(rows),ev.evaluate(d,g,"other4")[0]


def main():
    inputs=[]
    parts=[]
    for t in ("t2_etf","t2_loo"):
        d=trace(t)
        parts.append(analyze(t,d))
        path=OUT/f"jump/{t}.parquet"
        common.atomic_parquet(path,d)
        inputs.extend([path,OUT/f"final/{t}.parquet"])
    for k,tables in zip(("attribution","paired"),zip(*parts)):
        path=ROOT/f"jump/{k}.csv"
        csv(path,pd.concat(tables,ignore_index=True))
        inputs.append(path)
    common.atomic_json(ROOT/"jump/audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in inputs}))
    print("Five-session traces verified.")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
