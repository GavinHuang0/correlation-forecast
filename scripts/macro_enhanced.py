"""Repeat 3B–D after patching the 14 missing weekly estimates with dated surveys."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_evidence as ev, macro_jump as j
from scripts.macro_followup import extra,SUP,PRINTKEYS
from scripts.macro_features import OUT,ROOT,STORE,common,DATE,MARKET,csv,standardize,assemble
from scripts.macro_stock import TARGETS,reference,market_to_stocks,shifts,FIRST,META

SAVE=ROOT/"enhanced"
CACHE=OUT/"enhanced"


def archive():
    d=pd.read_csv(ROOT/"inputs/prints.csv")
    q=pd.read_csv(SUP).rename(columns={"source_url":"other_url","forecast":"other"})
    m=d.merge(q,on=PRINTKEYS,how="left",validate="1:1")
    if not m.other.isna().equals(m.weekly.notna()) or len(q)!=m.other.count():
        raise ValueError("Supplement does not exactly cover the gaps")
    m["consensus"]=m.weekly.fillna(m.other)
    m["consensus_source"]=m.poll.fillna("Bloomberg consensus via First Trust")
    m["consensus_date"]=m.published.fillna(m.publication_date)
    m["consensus_url"]=m.url.fillna(m.other_url)
    if not (m.consensus_date<m.release_date).all() or m.consensus_url.isna().any():
        raise ValueError("Check consensus provenance")
    m["surprise"]=m.actual-m.consensus
    for _,block in m.groupby("indicator"):
        z,rms=standardize(block.surprise)
        m.loc[block.index,"prior_rms"]=rms
        m.loc[block.index,"surprise_z"]=z
    cols=["release_date","release_time_et","period","indicator","unit","actual","consensus","surprise",
          "prior_rms","surprise_z","release_id","source_url","consensus_date","consensus_source","consensus_url"]
    csv(SAVE/"matched.csv",m[cols])
    m["weekly_z"]=m.surprise_z
    return assemble(m,pd.read_csv(ROOT/"inputs/fed.csv"),"weekly")


def market_scores(h,test):
    for outcome,metric in [("actual","level"),("event","prob"),("excess","tail")]:
        for alt,ref in [("surprise","base"),("interact","base"),("response_add","response")]:
            def loss(name):
                return (test[metric+"_"+name]-test[outcome].astype(float)).pow(2)
            a,b=loss(alt),loss(ref)
            keep=test[DATE].ne("2025-04-04")
            yield dict(horizon=h,metric=metric,model=alt,reference=ref,dates=len(test),
                       mse=a.mean(),base_mse=b.mean(),gain=100*(1-a.sum()/b.sum()),
                       omit_apr4=100*(1-a[keep].sum()/b[keep].sum()))


def sensitivity(t,p,daily,files):
    """Use the competing 2C forecast's own earlier residuals for the direct corrections."""
    prior=STORE/f"shocks/checks/{t}.parquet"
    files.extend([prior,OUT/"daily.parquet"])
    other=pd.read_parquet(prior)
    pd.testing.assert_frame_equal(other[META],p[META])
    p["fixed25"]=other.fixed25
    hist,_=reference(t)
    hist.loc[hist[DATE].ge(FIRST),"current"]=p.fixed25.to_numpy()
    hist["resid"]=(hist.actual_fisher_z-hist.current).where(~hist.extended)
    prices=pd.read_parquet(MARKET,columns=[DATE,"m_early","m_resp","m_resp_abs"])
    tests=[]
    for tag,frame in [("main",pd.read_parquet(OUT/"daily.parquet")),("aug",daily)]:
        features=frame.merge(prices,on=DATE,validate="1:1")
        change,_=shifts(t,hist,features,tag)
        for c in ("numerical","interact"):
            key="fixed_"+tag+"_"+c
            p[key]=p.fixed25+p[DATE].map(change[c]).where(~p.extended,0.)
            tests.append((key,"fixed25"))
    for c in ("level_response_add","tail_response_add"):
        key="fixed_aug_"+c
        p[key]=p.fixed25+(p[c]-p.current)
        tests.append((key,"fixed25"))
    a=daily.merge(prices,on=DATE,validate="1:1")
    change,_=shifts(t,reference(t)[0],a,"weekly")
    available=p[DATE].map(a.set_index(DATE).ppi_known).eq(1)
    p["augmented_ppi"]=p.current+p[DATE].map(change.ppi_only).where(available&~p.extended,0.)
    p["augmented_prices"]=p.current+p[DATE].map(change.prices).where(~p.extended,0.)
    return {"fixed":tests,"exploratory":[("augmented_ppi","current"),("augmented_prices","current")]}


def main():
    daily=archive()
    pd.testing.assert_frame_equal(daily,extra(),check_exact=True)
    market=pd.read_parquet(j.HISTORY)
    overnight=pd.read_parquet(j.old.PRE)
    common.atomic_parquet(CACHE/"daily.parquet",daily)
    files=[SUP,ROOT/"inputs/prints.csv",ROOT/"inputs/fed.csv",SAVE/"matched.csv",CACHE/"daily.parquet",
           j.CALENDAR,j.HISTORY,j.old.PRE,MARKET]
    rows,log=[],[]
    for h in [1,5]:
        prev=j.old.OUT/f"full{h}.parquet"
        original=j.OUT/f"h{h}.parquet"
        data=j.panel(h,market,overnight,daily)
        full,fits=j.fit(h,data,j.old.panel(h,market,overnight),pd.read_parquet(prev))
        log.extend(fits)
        test=full.loc[full[DATE].ge(j.START)].reset_index(drop=True)
        unchanged=[k for k in test if not k.endswith(("_surprise","_interact","_response_add"))]
        pd.testing.assert_frame_equal(test[unchanged],pd.read_parquet(original,columns=unchanged),check_exact=True)
        if not np.isfinite(test.select_dtypes("number")).all().all():
            raise ValueError("Missing market outputs")
        base=test.merge(daily[[DATE,"known"]],on=DATE,validate="1:1")
        if len(base)!=len(test) or base.known.sum()!=84 or base.release.sum()!=85:
            raise ValueError("Incorrect release coverage")
        rows.extend(market_scores(h,test))
        files.extend([original,prev])
        for name,d in [("full",full),("h",test)]:
            path=CACHE/f"{name}{h}.parquet"
            common.atomic_parquet(path,d)
            files.append(path)
    scores=[]
    for t in TARGETS:
        _,p=reference(t)
        market_to_stocks(t,p,"enhanced")
        follow=OUT/f"followup/{t}.parquet"
        q=pd.read_parquet(follow)
        pd.testing.assert_frame_equal(p[[DATE,"current"]],q[[DATE,"current"]],check_exact=True)
        names=["augmented_numerical","augmented_interact"]
        p[names]=q[names]
        cases={"direct":[(k,"current") for k in names]+[(names[1],names[0])],
               "transfer":[(k,"current") for k in p if k.startswith(("level_","tail_","gate_"))],
               "increment":[("gate_surprise","gate_base"),("gate_interact","gate_base"),
                            ("gate_response_add","gate_response")]}
        cases.update(sensitivity(t,p,daily,files))
        s,_=ev.evaluate(p,cases,"enhanced")
        scores.append(s)
        path=CACHE/f"{t}.parquet"
        common.atomic_parquet(path,p)
        files.extend([path,follow])
    for key,table in [("scores",pd.concat(scores,ignore_index=True)),("market",rows),("fits",log)]:
        path=SAVE/f"{key}.csv"
        csv(path,table)
        files.append(path)
    common.atomic_json(SAVE/"audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
