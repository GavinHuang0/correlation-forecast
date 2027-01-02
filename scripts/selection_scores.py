"""Matched errors, block intervals, incremental tests and 4D decision screen."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_evidence as ev
from scripts.selection_panel import (ROOT,OUT,HISTORY,H,MODELS,UPDATE,MIX,FAMILIES,
                                     MACRO,REFS,TARGETS,DATE,valid,common,csv,incumbent)


def comparisons():
    main={r:[(m,r) for m in MODELS+REFS if m!=r] for r in REFS}
    main["ensemble"]=[(m,base) for m,members in MIX.items() for base in members if base!="current"]
    main["path"]=[("path_lag","prior_only"),("path_quarter","fixed25"),("hy_path252","hy_refit252")]
    main["components"]=[]
    for suffix,base in {"63":"match_online63","252":"match_online252","split":"joint_split",
                        "smooth":"smooth_online252"}.items():
        fixed,refit="hy_fixed"+suffix,"hy_refit"+suffix
        main["components"].extend([(fixed,base),(refit,base),(refit,fixed)])
    main["components"].append(("hy_path252","match_online252"))
    main["reports"]=[("report_both","report_prices"),("report_both","ppi"),
                     ("mix_ppi","mix_three"),("mix_prices","mix_three"),("mix_both","mix_three")]
    main["adaptive"]=[(m,"mix_four") for m in UPDATE]
    return main


def screen(p,s):
    """Use the plan's fixed validation filters. The fallback is always the 2C reference."""
    t=p.target.iat[0]
    names=list(MODELS)
    def compare(ref,scale="z"):
        return s[(s.family==ref)&(s.scale==scale)].set_index("model").loc[names]
    a=compare("current")
    tab=a[["gain","wins","lo","hi","lo20","hi20","sim_lo","sim_hi"]].copy()
    tab["raw"]=compare("current","rho").gain
    tab["total"]=compare("registered").gain
    tab["total_raw"]=compare("registered","rho").gain
    for k in ["gain","lo","lo20"]: tab["tuned_"+k]=compare("benchmark")[k]
    sq=p[names+["current"]].sub(p.actual_fisher_z,axis=0).pow(2)
    def gain(v):
        return 100*(1-v[names]/v.current)
    for part,mask in [("jump",p.jump),("nonjump",~p.jump),("ex_25H1",p.fold.ne("fold_11")),
                      ("ex_spring",~p[DATE].between("2025-03-24","2025-04-11"))]:
        tab[part]=gain(sq[mask].mean())
    def wins_by(groups):
        g=sq.groupby(groups).mean()
        return (100*(1-g[names].div(g.current,axis=0))>1e-9).sum()
    tab["industries"]=wins_by(p.sector)
    tab["stocks"]=wins_by(p.stock)
    tab["offsets"]=wins_by(p.session.mod(5)) if H[t]==5 else np.nan
    tab["stage"]=tab.index.map({m:k for k,v in FAMILIES.items() for m in v})
    tests={"diagnostic":~tab.index.isin(UPDATE+MACRO),
           "same_as_current":tab.index!=incumbent(t),
           "margin":tab.gain>=.05,"raw":tab.raw>0,"halves":tab.wins>=3,"industries":tab.industries>=3,
           "offsets":tab.offsets.fillna(5)>=3,"without_25H1":tab.ex_25H1>0,
           "jumps":tab.jump>=0,"ordinary":tab.nonjump>=0,
           "tuned10":tab.tuned_lo>0,"tuned20":tab.tuned_lo20>0}
    checks=pd.DataFrame(tests,index=tab.index)
    tab["passed"]=checks.all(axis=1)
    tab["failed"]=checks.apply(lambda q:"|".join(checks.columns[~q]),axis=1)
    tab=tab.reset_index().sort_values(["gain","model"],ascending=[False,True])
    selected=tab.loc[tab.passed,"model"].iat[0] if tab.passed.any() else incumbent(t)
    tab["selected"]=tab.model.eq(selected)
    tab.insert(0,"target",t)
    return tab


def diversification(p):
    """Fisher squared-loss decomposition. Averaging gain vs average loss equals disagreement."""
    for mix,parts in MIX.items():
        x=p[list(parts)]
        err=x.sub(p.actual_fisher_z,axis=0)
        mse=err.pow(2).mean()
        loss=(p[mix]-p.actual_fisher_z).pow(2).mean()
        disagreement=x.sub(p[mix],axis=0).pow(2).to_numpy().mean()
        np.testing.assert_allclose(mse.mean()-loss,disagreement,atol=1e-14,rtol=0)
        corr=err.corr().to_numpy()
        yield dict(target=p.target.iat[0],model=mix,components="|".join(parts),mean_mse=mse.mean(),
                   best_member=mse.idxmin(),best_mse=mse.min(),mixture_mse=loss,
                   disagreement=disagreement,diversification_gain=100*disagreement/mse.mean(),
                   vs_best=100*(1-loss/mse.min()),residual_corr=corr[np.triu_indices(len(parts),1)].mean())


def compare_previous(scores):
    old=pd.read_csv(HISTORY/"scorecard/through_2c.csv")
    keys=["target","model","reference","scale"]
    rows=old.merge(scores[scores.family.isin(REFS)],on=keys,how="left",validate="1:1",suffixes=("_old",""))
    for field in ["rows","dates","gain","lo","hi","wins","lo20","hi20","fold_10","fold_11","fold_12","fold_13"]:
        np.testing.assert_allclose(rows[field],rows[field+"_old"],rtol=0,atol=1e-8)
    return len(rows)


def main():
    files=[ROOT/"panel.json",HISTORY/"scorecard/through_2c.csv"]
    scores,metrics,screening,mixtures,later=[],[],[],[],[]
    for t in TARGETS:
        path=OUT/f"panel/{t}.parquet"
        p=pd.read_parquet(path)
        valid(p,t)
        files.append(path)
        s,m=ev.evaluate(p,comparisons(),"all")
        scores.append(s)
        metrics.append(m.assign(mse=m.rmse**2))
        mixtures.extend(diversification(p))
        decision=screen(p,s)
        screening.append(decision)
        tail=p[p.fold.ne("fold_10")]
        group={"later":[(k,r) for k in UPDATE for r in ("current","mix_four")]}
        later.append(ev.evaluate(tail,group,"from_2025")[0])
        print(t,decision.passed.sum(),decision.loc[decision.selected,"model"].iat[0],flush=True)
    union=pd.concat(scores,ignore_index=True)
    matched=compare_previous(union)
    for key,d in [("scores",union),("metrics",pd.concat(metrics)),("screen",pd.concat(screening)),
                  ("diversification",mixtures),("later",pd.concat(later))]:
        path=ROOT/f"{key}.csv"
        csv(path,d)
        files.append(path)
    print("Reproduced",matched,"historical comparisons.")
    common.atomic_json(ROOT/"scoring.json",dict(reproduced=matched,files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
