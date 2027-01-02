"""Replay the same as-of corrections for each 1F.2 model on the 30 original firms."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.extend_fit import OUT,ROOT,ft,ind,SEMI,INDEX,LABELS,CASES,common,csv,DATE

META=ind.META+["jump","session"]
CAL=ind.cal


def primary(t):
    return "fixed" if t.startswith("t1") else "native"


def model_tags(t):
    return ("native","fixed") if t.startswith("t1") else ("native","fixed","wide")


def cases(t):
    return CASES+(("plus",) if t.endswith("loo") else ())


def joint(t,control_only=False):
    d=pd.read_parquet(OUT/f"control/{t}.parquet")
    if not control_only:
        newer=pd.read_parquet(OUT/f"extended/{t}.parquet")
        common_cols=INDEX+LABELS+["target","end_date"]
        pd.testing.assert_frame_equal(d[common_cols],newer[common_cols],check_exact=True)
        d=d.join(newer.drop(columns=common_cols))
        for tag in model_tags(t):
            # No semiconductor change, including at the start of the residual history.
            d["hold_"+tag]=d["four_"+tag].where(d.sector.ne(SEMI),d["control_"+tag])
    return d


def run_one(t,flags,states,control_only=False):
    prior=ind.DATA/f"{t}.parquet"
    orig=ft.OUT/f"adaptation/final/{t}.parquet"
    d=joint(t,control_only)
    tags=model_tags(t)
    keys=["control"] if control_only else ["control",*cases(t),"hold"]
    names=[k+"_"+tag for k in keys for tag in tags]
    h=CAL.HORIZONS[t]
    df,x=CAL.features(t)
    raw=CAL._align(df,d,names)
    levels,audit=ind.calibrate(t,df,x,raw,states)
    p=ind.profile.baseline(t)
    mask=df.fold.isin(CAL.TEST)
    pd.testing.assert_frame_equal(df.loc[mask,INDEX].reset_index(drop=True),p[INDEX])
    days=ind.market_days(h)
    sessions=CAL.cal.sessions()
    ctx=days.set_index(DATE)[["vix","vix_change","market_move","market_abs"]]
    panel=p.join(ctx.rename(columns={"vix_change":"vix_jump"}),on=DATE,validate="m:1")
    out=p[ind.META].join(raw.loc[mask].reset_index(drop=True).add_prefix("base_"))
    for name in names:
        value=levels[name].where(~p.extended,p.baseline)
        if name.startswith("hold_"):
            # Keep the same underlying semiconductor forecasts for downstream corrections.
            base="control_"+name.split("_",1)[1]
            value=value.where(p.sector.ne(SEMI),levels[base].where(~p.extended,p.baseline))
            pred=ind.downstream(t,panel.assign(baseline=value),sessions,flags,days)
            out[name]=pred.where(p.sector.ne(SEMI),out[base])
        else:
            out[name]=ind.downstream(t,panel.assign(baseline=value),sessions,flags,days)
    old=pd.read_parquet(prior)
    other=pd.read_parquet(orig)
    out=out.loc[out.fold.isin(ind.WINDOWS)].reset_index(drop=True)
    out[["jump","session"]]=old[["jump","session"]]
    for a in (old,other):
        pd.testing.assert_frame_equal(out[META],a[META],check_exact=True)
    for pre in ("base_",""):
        np.testing.assert_allclose(out[pre+"control_native"],other[pre+"full"],atol=1e-10,rtol=0)
        np.testing.assert_allclose(out[pre+"control_fixed"],other[pre+"tuned"],atol=1e-10,rtol=0)
    if not out.loc[out.extended,names].eq(other.loc[out.extended,"tuned"],axis=0).all().all():
        raise ValueError("Earnings forecasts changed")
    if not np.isfinite(out[names]).all().all():
        raise ValueError("Missing forecasts")
    if not control_only:
        for tag in tags:
            sub=out[out.sector.eq(SEMI)]
            np.testing.assert_array_equal(sub["hold_"+tag],sub["control_"+tag])
    mode="reference" if control_only else "final"
    path=OUT/f"{mode}/{t}.parquet"
    common.atomic_parquet(path,out)
    csv(ROOT/f"{mode}/{t}.csv",audit)
    print(t,len(out),len(names),out.extended.sum(),flush=True)
    files=[prior,orig,path,OUT/f"control/{t}.parquet",ft.OUT/f"jumps/market{h}.parquet",
           ft.OUT/f"protected/{t}.parquet"]
    if not control_only:
        files.append(OUT/f"extended/{t}.parquet")
    return files


def main(controls):
    flags=ind.gap_flags()
    states=ind.adaptive.market()
    files=[ind.DATA/"gap_flags.parquet",ft.OUT/"jumps/response.parquet",ft.PATHS.panel]
    for t in ind.TARGETS:
        files.extend(run_one(t,flags,states,controls))
    mode="reference" if controls else "final"
    common.atomic_json(ROOT/f"{mode}/audit.json",dict(files={f.as_posix():common.sha256_file(f) for f in files}))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--controls",action="store_true")
    with threadpool_limits(limits=1):
        main(a.parse_args().controls)
