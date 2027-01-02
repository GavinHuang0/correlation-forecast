"""2A. Incremental pre-open shocks on three scales, using completed residuals only."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.shock_reference import (ROOT, OUT, STORE, TARGETS, H, DATE, KEYS, META,
                                     ind, csv, common, reference, audit)
from scripts.jump_models import PRICE, PRE

PATH = ["m_gap","m_abs","m_resp","m_resp_abs","m_path","m_reversal"]
BREADTH = ["m_common","m_breadth","m_disp","m_tail","m_align","m_fund","m_fund_disp","m_fresh"]
SECTOR = ["s_gap","s_abs","s_relative","s_breadth","s_common","s_disp","s_resp_abs","s_obs"]
STOCK = ["x_gap","x_abs","x_relative","x_peer","x_align","x_path","x_resp_abs","x_obs","x_age","x_count"]
def OLD(cols):
    return ["lag20_"+k for k in cols]
GROUPS = {"primary":[("combined","incumbent")],
          "scales":[(k,"incumbent") for k in ("market","sector_only","stock_only","local","unshrunk","delayed")],
          "market":[(k,"incumbent") for k in ("spy","early_block","path","breadth")],
          "stock":[(k,"incumbent") for k in ("relative","stock_path","coverage")],
          "increment":[("combined","market"),("combined","local"),("combined","delayed")]}
GROUPS["freshness"] = [("fresh","incumbent"),("fresh","combined")]
EXTRA = {"last_gap":["m_gap","m_abs"],"reaction":["m_resp","m_resp_abs"],
         "path_risk":["m_path","m_reversal"],"variation":["m_path"],
         "path_delayed":OLD(PATH)}
GROUPS["decomposition"] = [(key,"incumbent") for key in EXTRA]+[("path_local","incumbent"),
                           ("path_local","path"),("path","path_delayed")]


def datasets(prefix=""):
    m,s = (pd.read_parquet(OUT/f"features/{prefix}{part}.parquet") for part in ["market","stocks"])
    m = m.merge(pd.read_parquet(STORE/"jumps/response.parquet",columns=[DATE,*PRE]),
                how="left",on=DATE,validate="1:1").sort_values(DATE)
    np.testing.assert_allclose(m.m_early,m.spy_overnight,atol=1e-10,rtol=0)
    s["x_obs"] = s.x_gap.notna().astype(float)
    s["s_obs"] = s.s_gap.notna().astype(float)
    s = s.sort_values(KEYS)
    if not s.groupby(DATE).size().eq(30).all() or s.duplicated(KEYS).any():
        raise ValueError("Incomplete stock calendar")
    if not pd.DatetimeIndex(m[DATE]).equals(pd.DatetimeIndex(s[DATE].unique())):
        raise ValueError("Inconsistent price dates")
    m[OLD(PATH+BREADTH)] = m[PATH+BREADTH].shift(20)
    s[OLD(SECTOR+STOCK)] = s.groupby("stock")[SECTOR+STOCK].shift(20)
    return m,s


def fit(data,train,test,y,cols,center=None):
    """Standardize on the training data, impute missing shocks at the training mean."""
    a,b = [data.loc[idx,cols].to_numpy(float) for idx in (train,test)]
    mean,sd = np.nanmean(a,axis=0),np.nanstd(a,axis=0)
    if not np.isfinite(mean+sd).all():
        raise ValueError("No historical support")
    def transform(z):
        u = (np.where(np.isfinite(z),z,mean)-mean)/np.where(sd>1e-9,sd,1.)
        return np.clip(u,-4.,4.)
    x,v = transform(a),transform(b)
    response = y.loc[train].to_numpy()
    intercept = response.mean() if center is None else 0.
    if center is None:
        # Recentering after clipping reproduces the unpenalized intercept of the incumbent.
        x,v = x-x.mean(0),v-x.mean(0)
    else:
        def within(z,mask):
            key = pd.MultiIndex.from_frame(data.loc[mask,center])
            block = pd.DataFrame(z,index=key)
            return (block-block.groupby(level=list(range(len(center)))).transform("mean")).to_numpy()
        x,v = within(x,train),within(v,test)
    beta = np.linalg.solve(x.T@x+np.eye(len(cols))*len(x), x.T@(response-intercept))
    return v@beta+intercept,dict(zip(cols,beta))


def adjustment(t,m,s):
    d = pd.read_parquet(OUT/f"reference/{t}.parquet").merge(s,on=KEYS,how="left",validate="1:1")
    if d.x_obs.isna().any():
        raise ValueError("Missing overnight date")
    market = ind.market_days(H[t])[[DATE,"fold","end_date",*PRICE]].merge(m,on=DATE,validate="1:1")
    valid = ~d.extended
    err = (d.actual_fisher_z-d.incumbent+d.early).where(valid)
    daily = err.groupby(d[DATE]).mean()
    if not pd.DatetimeIndex(market[DATE]).equals(daily.index):
        raise ValueError("Incorrect market comparison")
    market["resid"] = daily.to_numpy()
    # Sector predictors are averaged across the six members, including excluded peers' separate measures.
    block = [DATE,"sector"]
    for col in SECTOR+OLD(SECTOR):
        d[col] = d.groupby(block)[col].transform("mean")
    secerr = err.groupby([d[DATE],d.sector]).transform("mean")
    sector_y = secerr-d[DATE].map(daily)
    stock_y = err-secerr
    combined = pd.DataFrame(index=d.index)
    logs,coefs = [],[]
    for f in ind.WINDOWS:
        i,j = ind.jump.split(d,f)
        train,test = i&valid,j&valid
        a,b = ind.jump.split(market,f)
        a &= market.resid.notna()
        first,last = d.loc[j,DATE].min(),d.loc[train,"end_date"].max()
        if last>=first or market.loc[a,"end_date"].max()>=first:
            raise ValueError("Premature residual")
        logs.append(dict(target=t,fold=f,first_test=first,last_label=last,train_rows=train.sum(),
                         train_dates=a.sum(),test_rows=j.sum(),test_dates=b.sum(),protected=(j&~valid).sum()))
        base = PRICE+(PRE if H[t]==5 else [])
        models = {"prior":PRICE,"spy":PRICE+PRE[:2],"early_block":PRICE+PRE,
                  "path":base+PATH,"breadth":base+BREADTH,"market":base+PATH+BREADTH,
                  "stale_market":base+OLD(PATH+BREADTH)}
        models.update({key:base+cols for key,cols in EXTRA.items()})
        estimated = {}
        for name,cols in models.items():
            pred,beta = fit(market,a,b,market.resid,cols)
            estimated[name] = d.loc[test,DATE].map(pd.Series(pred,index=market.loc[b,DATE]))
            coefs.extend(dict(target=t,fold=f,model=name,feature=k,beta=z) for k,z in beta.items())
        before = estimated["early_block"] if H[t]==5 else estimated["prior"]
        old = d.loc[test,"early"]
        np.testing.assert_allclose(before-estimated["prior"],old,rtol=0,atol=1e-10)
        for name in models:
            combined.loc[test,name] = estimated[name]-before
        for name,cols in {"sector":SECTOR,"stock":STOCK,"stale_sector":OLD(SECTOR),"stale_stock":OLD(STOCK),
                          "relative":["x_relative","x_peer","x_align","x_abs"],
                          "stock_path":["x_gap","x_path","x_resp_abs"],
                          "coverage":["x_age","x_obs","x_count"]}.items():
            sec = name.endswith("sector")
            pred,beta = fit(d,train,test,sector_y if sec else stock_y,cols,[DATE] if sec else block)
            combined.loc[test,name] = pred
            coefs.extend(dict(target=t,fold=f,model=name,feature=k,beta=z) for k,z in beta.items())
    use = d.fold.isin(ind.WINDOWS)
    p = reference(t)[META].copy()
    pd.testing.assert_frame_equal(d.loc[use,ind.META].reset_index(drop=True),p[ind.META])
    p["incumbent"] = d.loc[use,"incumbent"].to_numpy()
    z = combined.loc[use].reset_index(drop=True)
    z.loc[p.extended,:] = 0.
    z["local"] = z.sector+z.stock
    z["unshrunk"] = z.market+z.local
    z["path_local"] = z.path+z.local
    z["combined"] = .5*z.unshrunk
    z["delayed"] = .5*(z.stale_market+z.stale_sector+z.stale_stock)
    for name in ("market","sector","stock","local","relative","stock_path","coverage"):
        z[name] *= .5
    if not np.isfinite(z.to_numpy()).all():
        raise ValueError("Missing test shift")
    z = z.rename(columns={"sector":"sector_only", "stock":"stock_only"})
    for name in sorted(set(k for cases in GROUPS.values() for pair in cases for k in pair)-{"incumbent","fresh"}):
        if name in p.columns:
            raise ValueError("Overwriting forecast metadata")
        p[name] = p.incumbent+z[name]
    p["without_early"] = p.incumbent+z.prior
    if H[t]==5:
        np.testing.assert_allclose(p.early_block,p.incumbent,rtol=0,atol=1e-10)
    return p,logs,coefs


def main():
    m,s = datasets()
    a,b = datasets("fresh")
    files = [OUT/f"features/{k}.parquet" for k in ("market","stocks","freshmarket","freshstocks")]
    files.append(STORE/"jumps/response.parquet")
    logs,betas = [],[]
    for t in TARGETS:
        p,log,beta = adjustment(t,m,s)
        newer,check,slopes = adjustment(t,a,b)
        if log!=check:
            raise ValueError("Changing price availability changed fit dates")
        p["fresh"] = newer.combined
        betas.extend([dict(**row,prices="08:45") for row in slopes])
        path = OUT/f"adjust/{t}.parquet"
        common.atomic_parquet(path,p)
        logs.extend(log)
        betas.extend([dict(**row,prices="latest") for row in beta])
        files.extend([path,OUT/f"reference/{t}.parquet",STORE/f"extension/final/{t}.parquet",
                      STORE/f"jumps/market{H[t]}.parquet"])
        print(t,len(p),p.extended.sum(),flush=True)
    for key,table in [("fits",logs),("slopes",betas)]:
        path = ROOT/f"adjust/{key}.csv"
        csv(path,table)
        files.append(path)
    audit("adjust",files)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
