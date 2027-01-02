"""3B–D. Apply prior-only macro corrections to the four post-2C research forecasts."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.shock_reference import H,META,KEYS,TARGETS,ind,SEMI
from scripts.shock_blend import ramp
from scripts.shock_detect import trailing
from scripts.macro_features import ROOT,OUT,STORE,KINDS,SOURCES,DATE,MARKET,common,csv

FIRST=pd.Timestamp("2024-07-01")
CAL=[k+"_day" for k in KINDS]
PRICES=["m_early","m_resp","m_resp_abs","reaction","reaction_abs"]
SIGNED=[k+"_z" for k in KINDS]
SIZE=[k+"_abs" for k in KINDS]
X=SIGNED+SIZE
INTER=["confirm","amplify"]
BASE=CAL+PRICES
DESIGNS={"calendar":CAL,"prices":BASE,"signed":BASE+SIGNED,"size":BASE+SIZE,
         "numerical":BASE+X,"interact":BASE+X+INTER,"pooled":BASE+["magnitude","direction"],
         "bls_only":BASE+["cpi_z","jobs_z","ppi_z","cpi_abs","jobs_abs","ppi_abs"],
         "fed_only":BASE+["fed_z","fed_abs"]}
for family in ("cpi","ppi","jobs"):
    DESIGNS[family+"_only"]=BASE+[family+"_z",family+"_abs"]


def reference(t):
    """The first half of 2024 only initializes the error history."""
    early=pd.read_parquet(STORE/f"shocks/reference/{t}.parquet")
    test=pd.read_parquet(STORE/f"shocks/checks/{t}.parquet")
    key="overnight" if H[t]==1 else "prior_only"
    mask=early[DATE].ge(FIRST)
    cols=ind.META
    pd.testing.assert_frame_equal(early.loc[mask,cols].reset_index(drop=True),test[cols])
    data=early[cols].copy()
    data["current"]=early.incumbent
    data.loc[mask,"current"]=test[key].to_numpy()
    p=test[META].copy()
    p["current"]=test[key]
    data["resid"]=(data.actual_fisher_z-data.current).where(~data.extended)
    return data,p


def ridge(tr,te,cols,label):
    # The intercept is unpenalized. Test values have no influence on clipping or scaling.
    a,b=(q[cols].to_numpy(float) for q in (tr,te))
    if not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid regression sample")
    mean,sd=a.mean(0),a.std(0)
    def scale(x):
        return np.divide(x-mean,sd,out=np.zeros_like(x),where=sd>1.e-9).clip(-3.,3.)
    x,v=scale(a),scale(b)
    x,v=x-x.mean(0),v-x.mean(0)
    y=tr[label].to_numpy(float)
    coef=np.linalg.solve(x.T@x+len(tr)*np.eye(len(cols)),x.T@(y-y.mean()))
    return y.mean()+v@coef


def inputs(signal,span=1):
    d=signal.copy()
    d["magnitude"]=d[SIZE].sum(axis=1)
    d["direction"]=d[SIGNED].sum(axis=1)
    if span>1:
        cols=CAL+X+INTER+["reaction","reaction_abs","magnitude","direction"]
        a=d[cols].copy()
        for k in range(1,span):
            d[cols]+=(.5**k)*a.shift(k,fill_value=0.)
        d["known"]=d.known.rolling(span,min_periods=1).max()
    return d


def shifts(t,history,features,source,span=1,cold=False):
    daily=history.groupby(["fold",DATE,"end_date"],as_index=False).resid.mean()
    d=daily.merge(inputs(features,span),on=DATE,how="left",validate="1:1")
    accepted=d.known.eq(1)&d.resid.notna()
    logs=[]
    cols=DESIGNS if source=="weekly" and span==1 and not cold else {
        k:DESIGNS[k] for k in ("prices","numerical","interact")}
    result=pd.DataFrame(0.,index=d.index,columns=list(cols))
    for fold in ind.WINDOWS:
        train,test=ind.jump.split(d,fold)
        if cold and fold==ind.WINDOWS[0]: continue
        if cold: train &= d[DATE].ge(FIRST)
        # Only historical residuals govern training. Forecast eligibility is observable.
        tr=d.loc[train&accepted]
        j=test&d.known.eq(1)
        first=d.loc[test,DATE].min()
        if tr.end_date.max()>=first or tr.empty:
            raise ValueError("Invalid macro history")
        for name,f in cols.items():
            result.loc[j,name]=ridge(tr,d.loc[j],f,"resid")
        logs.append(dict(target=t,source=source,span=span,cold=cold,fold=fold,train=len(tr),
              first_train=tr[DATE].min(),last_label=tr.end_date.max(),first_test=first,
              active=int(j.sum()),test=int(test.sum())))
    ref=result.prices.copy()
    u=.5*result.sub(ref,axis=0)
    if "calendar" in cols:
        u["calendar"]=.5*result.calendar
        u["prices"]=.5*ref
        u["price_change"]=.5*(ref-result.calendar)
        u["complete"]=.5*result.interact
        u["full_change"]=2*u.interact
        u["interaction_only"]=u.interact-u.numerical
    u.index=d[DATE]
    return u,logs


def local_shifts(history,market,stock):
    """Sensitivity to sector and stock price reactions on BLS mornings."""
    data=history.merge(stock[KEYS+["s_resp_abs","x_resp_abs"]],on=KEYS,validate="1:1")
    data=data.merge(market[[DATE,"same_day","known","magnitude"]],on=DATE,how="left",validate="m:1")
    active=~data.extended&data.same_day.eq(1)&data.known.eq(1)
    d=data.loc[active].copy()
    d["net"]=d.resid-d.groupby(DATE).resid.transform("mean")
    out=pd.Series(0.,index=data.index)
    for fold in ind.WINDOWS:
        tr,te=ind.jump.split(d,fold)
        block=d.copy()
        controls=[]
        for c in ["s_resp_abs","x_resp_abs"]:
            block[c+"_seen"]=block[c].notna().astype(float)
            block[c]=block[c].fillna(block.loc[tr,c].mean())
            controls.extend([c,c+"_seen"])
        more=[]
        for c in controls:
            block[c]-=block.groupby(DATE)[c].transform("mean")
            block[c+"_macro"]=block.magnitude*block[c]
            more.append(c+"_macro")
        def model(f):
            return ridge(block[tr],block[te],f,"net")
        change=pd.Series(model(controls+more)-model(controls),index=block.index[te])
        out.loc[te[te].index]=.5*(change-change.groupby(block.loc[te,DATE]).transform("mean"))
    return out.loc[data[DATE].ge(FIRST)].reset_index(drop=True)


def market_to_stocks(t,p,folder="jump"):
    h=H[t]
    j=pd.read_parquet(OUT/f"{folder}/h{h}.parquet").set_index(DATE)
    if not pd.DatetimeIndex(p[DATE].unique()).equals(j.index): raise ValueError("Bad market alignment")
    np.testing.assert_array_equal(p.jump,p[DATE].map(j.event))
    def transfer(a,b):
        # Translate the change in broad correlation to a change on the Fisher scale.
        return .25*(np.arctanh(a.clip(-.98,.98))-np.arctanh(b.clip(-.98,.98)))
    for case,ref in [("surprise","base"),("interact","base"),("response_add","response")]:
        delta=transfer(j["level_"+case],j["level_"+ref])
        tail=j["tail_"+case]-j["tail_"+ref]
        excess=transfer(j["level_"+ref]+tail,j["level_"+ref])
        for name,adjustment in [("level",delta),("tail",excess)]:
            p[name+"_"+case]=p.current+p[DATE].map(adjustment).where(~p.extended,0.)
            if case=="response_add":
                p[name+"_release"]=p.current+p[DATE].map(adjustment.where(j.release,0.)).where(~p.extended,0.)
    # A separate use of severity is to change the existing 2C blend weight.
    full=pd.read_parquet(OUT/f"{folder}/full{h}.parquet").set_index(DATE)
    b=pd.read_parquet(STORE/f"shocks/blend/{t}.parquet")
    adj=pd.read_parquet(STORE/f"shocks/adjust/{t}.parquet")
    for panel in [b,adj]:
        pd.testing.assert_frame_equal(panel[META],p[META])
    spread=(b.full_long-b.incumbent).where(~p.extended & p.sector.ne(SEMI),0.)
    for k in ["base","surprise","interact","response","response_add"]:
        ranks=pd.Series(trailing(full["tail_"+k])[0],index=full.index).loc[j.index]
        p["gate_"+k]=adj.combined+p[DATE].map(ramp(ranks))*spread


def run(t,signals,stock):
    history,p=reference(t)
    logs=[]
    def predict(src="weekly",span=1,cold=False):
        u,log=shifts(t,history,signals[src],src,span,cold)
        logs.extend(log)
        return u
    def add(name,v):
        p[name]=p.current+p[DATE].map(v).where(~p.extended,0.)
    shifts_main=predict()
    for col in shifts_main:
        add(col,shifts_main[col])
    for name in SOURCES[1:]:
        alt=predict(name)
        add(name,alt.numerical)
        add(name+"_int",alt.interact)
    for width in [3,5]:
        v=predict(span=width)
        add(f"carry{width}",v.numerical)
        add(f"carry{width}_int",v.interact)
    cold=predict(cold=True)
    add("later",cold.numerical)
    add("later_int",cold.interact)
    response=local_shifts(history,inputs(signals["weekly"]),stock)
    p["stock_response"]=p.current+response
    p["stock_combined"]=p.interact+response
    market_to_stocks(t,p)
    models=[c for c in p if c not in META]
    if not np.isfinite(p[models]).all().all(): raise ValueError("Missing predictions")
    if not p.loc[p.extended,models].eq(p.loc[p.extended,"current"],axis=0).all().all():
        raise ValueError("Protected window changed")
    return p,logs


def main():
    prices=pd.read_parquet(MARKET,columns=[DATE,"m_early","m_resp","m_resp_abs"])
    stock_path=STORE/"shocks/features/stocks.parquet"
    stock=pd.read_parquet(stock_path)
    signals={}
    files=[MARKET,stock_path]
    for name in SOURCES:
        path=OUT/("daily.parquet" if name=="weekly" else f"inputs/{name}.parquet")
        signals[name]=pd.read_parquet(path).merge(prices,on=DATE,validate="1:1")
        files.append(path)
    logs=[]
    for t in TARGETS:
        p,log=run(t,signals,stock)
        path=OUT/f"stock/{t}.parquet"
        common.atomic_parquet(path,p)
        logs.extend(log)
        files.extend([path,OUT/f"jump/h{H[t]}.parquet",OUT/f"jump/full{H[t]}.parquet",
                      *[STORE/f"shocks/{folder}/{t}.parquet" for folder in ["reference","checks","adjust","blend"]]])
        print(t,len(p),len(p.columns),flush=True)
    path=ROOT/"stock/fits.csv"
    csv(path,logs)
    common.atomic_json(ROOT/"stock/audit.json",dict(files={f.as_posix():common.sha256_file(f) for f in files+[path]}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
