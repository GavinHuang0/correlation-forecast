"""Independently recalculate the principal corrections and paired losses from saved data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.shock_reference import HISTORY,STORE,META,TARGETS,H,DATE,common

BASE=HISTORY/"macro"
CACHE=STORE/"macro"


def validate_hashes():
    hashes={}
    for file in BASE.rglob("*.json"):
        if file==BASE/"verification.json": continue
        entries=json.loads(file.read_bytes()).get("files")
        if not isinstance(entries,dict): continue
        for path,digest in entries.items():
            if not isinstance(digest,str): continue
            if hashes.setdefault(path,digest)!=digest: raise ValueError("Digest conflict "+path)
    for path,digest in hashes.items():
        if common.sha256_file(Path(path))!=digest: raise ValueError("Digest mismatch "+path)
    return len(hashes)


def reproduce(t,p,signals):
    prior=pd.read_parquet(STORE/f"shocks/reference/{t}.parquet")
    first=prior[prior[DATE]<p[DATE].min()].rename(columns={"incumbent":"current"})
    names=[DATE,"current","actual_fisher_z","extended","end_date"]
    z=pd.concat([first[names],p[names]],ignore_index=True)
    err=(z.actual_fisher_z-z.current).where(~z.extended)
    d=z[[DATE,"end_date"]].drop_duplicates().set_index(DATE)
    d=d.join(err.groupby(z[DATE]).mean().rename("error")).join(signals.set_index(DATE))
    controls=["cpi_day","ppi_day","jobs_day","fed_day","m_early","m_resp","m_resp_abs","reaction","reaction_abs"]
    addition=[k+"_"+stat for k in ("cpi","ppi","jobs","fed") for stat in ("abs","z")]
    for _,test in p.groupby("fold"):
        start=test[DATE].min()
        tr=d[d.end_date.lt(start)&d.known.eq(1)]
        q=d.loc[test[DATE].unique()]
        def pred(cols):
            x=tr[cols].to_numpy()
            def design(a):
                scaled=(a[cols].to_numpy()-x.mean(0))/np.where(x.std(0)>1e-9,x.std(0),np.inf)
                return np.column_stack([np.ones(len(a)),scaled.clip(-3,3)])
            a=np.vstack([design(tr),np.sqrt(len(tr))*np.eye(len(cols)+1)[1:]])
            y=np.r_[tr.error.to_numpy(),np.zeros(len(cols))]
            return design(q)@np.linalg.lstsq(a,y,rcond=None)[0]
        base=pred(controls)
        for name,extra in [("numerical",addition),("interact",addition+["confirm","amplify"])]:
            diff=pd.Series(.5*(pred(controls+extra)-base),index=q.index).where(q.known.eq(1),0.)
            candidate=test.current+test[DATE].map(diff).where(~test.extended,0.)
            np.testing.assert_allclose(candidate,test[name],atol=1e-12,rtol=0)


def validate_scores(p,rows):
    for scale,s in rows.groupby("scale"):
        names=sorted(set(s.model)|set(s.reference))
        err=p[names].sub(p.actual_fisher_z,axis=0) if scale=="z" else np.tanh(p[names]).sub(p.actual_correlation,axis=0)
        loss=err.pow(2)
        for k,values in [("gain",loss.mean()),*loss.groupby(p.fold).mean().iterrows()]:
            delta=100*(1-s.model.map(values)/s.reference.map(values))
            np.testing.assert_allclose(delta,s[k],rtol=0,atol=1e-8)
        if not (s.rows.eq(len(p)).all() and s.dates.eq(p[DATE].nunique()).all()):
            raise ValueError("Sample changed")
    return len(rows)


def run():
    summary={}
    market=pd.read_csv(BASE/"enhanced/market.csv")
    for h,rows in market.groupby("horizon"):
        data=pd.read_parquet(CACHE/f"enhanced/h{h}.parquet")
        for row in rows.itertuples():
            value={"level":"actual","prob":"event","tail":"excess"}[row.metric]
            def loss(name):
                e=data[value].astype(float)-data[row.metric+"_"+name]
                return e**2
            for part,expected in [(data[DATE].notna(),row.gain),(data[DATE].ne("2025-04-04"),row.omit_apr4)]:
                gain=100*(1-loss(row.model)[part].mean()/loss(row.reference)[part].mean())
                np.testing.assert_allclose(gain,expected,rtol=0,atol=1e-8)
    date=pd.read_parquet(CACHE/"daily.parquet")
    signals=date.merge(pd.read_parquet(STORE/"shocks/features/market.parquet"),on=DATE,validate="1:1")
    archives=("stock","followup","enhanced")
    for archive in archives:
        fits=pd.read_csv(BASE/f"{archive}/fits.csv")
        if not (fits.last_label<fits.first_test).all(): raise ValueError("Temporal overlap")
    for t in TARGETS:
        source=pd.read_parquet(STORE/f"shocks/checks/{t}.parquet")
        curr=source.overnight if H[t]==1 else source.prior_only
        steps=0
        for archive in archives:
            p=pd.read_parquet(CACHE/f"{archive}/{t}.parquet")
            pd.testing.assert_frame_equal(p[META],source[META],check_exact=True)
            np.testing.assert_array_equal(p.current,curr)
            keys=p.columns.difference(META)
            if not np.isfinite(p[keys]).all().all(): raise ValueError("Missing forecasts")
            if not p.loc[p.extended,keys].eq(curr[p.extended],axis=0).all().all(): raise ValueError("Unprotected")
            scores=pd.read_csv(BASE/f"{archive}/scores.csv")
            steps+=validate_scores(p,scores.loc[scores.target.eq(t)])
            if archive=="enhanced":
                np.testing.assert_array_equal(p.fixed25,source.fixed25)
                joined=pd.read_parquet(CACHE/"enhanced/daily.parquet").merge(
                    pd.read_parquet(STORE/"shocks/features/market.parquet"),on=DATE,validate="1:1")
                reproduce(t,p.rename(columns={"augmented_numerical":"numerical",
                                              "augmented_interact":"interact"}),joined)
                counts["supplemented"]=int(joined.loc[joined[DATE].isin(p[DATE]),"known"].sum())
                for tag,frame in [("main",signals),("aug",joined)]:
                    q=p[META].assign(current=p.fixed25,numerical=p["fixed_"+tag+"_numerical"],
                                     interact=p["fixed_"+tag+"_interact"])
                    reproduce(t,q,frame)
            if archive=="stock":
                reproduce(t,p,signals)
                days=p.drop_duplicates(DATE).merge(date,on=DATE,validate="1:1")
                counts=dict(rows=len(p),dates=len(days),protected=int(p.extended.sum()),report=int(days.report.sum()),
                            known=int(days.known.sum()),jump=int(days.jump.sum()),joint=int(days.loc[days.jump,"report"].sum()))
        summary[t]=dict(**counts,comparisons=steps)
        print(t,summary[t])
    for key,expected in [("rows",59160),("protected",8744)]:
        if sum(v[key] for v in summary.values())!=expected: raise ValueError(key)
    hashes=validate_hashes()
    common.atomic_json(BASE/"verification.json",dict(hashes=hashes,experiments=summary,enhanced_market=len(market)))
    print("Verified",hashes,"hashes.")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
