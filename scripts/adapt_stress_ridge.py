"""Walk-forward ridge controls for historical stress and prior crisis ablation."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_transfer as ft, learning_grid as grid
from scripts.industry_base import local_blocks
from scripts.adapt_stress_market import DEST, DATA

AGES = [126,252,504,1008]
RULES = ["full","roll3","roll5","h126","h252","h504","h1008","floor","mix"]
OMIT = ["omit19","omit20"]


def history(dates,end,calendar,origin):
    """Session ages computed from official sessions. Never drop intervening closures or missing dates."""
    pos = calendar.get_indexer(dates)
    age = calendar.searchsorted(origin)-pos
    if np.any(pos<0) or np.any(age<=0) or end.max()>=origin:
        raise ValueError("Unknown session or outcome overlaps forecast date")
    weights = {"full":np.ones(len(pos))}
    for k in [3,5]:
        weights["roll"+str(k)] = (dates>=origin-pd.DateOffset(years=k)).astype(float)
    for k in AGES:
        weights["h"+str(k)] = np.exp2(-age/k)
    weights["floor"] = .25+.75*weights["h252"]
    if origin>=pd.Timestamp("2021-01-01"):
        for year in [2019,2020]:
            weights["omit"+str(year)[2:]] = ((dates>pd.Timestamp(year,6,30)) | (end<pd.Timestamp(year,1,1))).astype(float)
    return weights


def design(x,y):
    return np.column_stack((np.ones(len(y)), np.nan_to_num(x), np.isnan(x), y))


def fit(train,valid,test,w_train,w_valid,tune_floor=None):
    """Select each penalty on unweighted prior-half loss. Apply weights only when fitting."""
    def fitted(d,w):
        m = d.T@(w[:,None]*d)
        return m
    t = np.stack([fitted(train,w) for w in w_train])
    v = valid.T@valid
    combined = t + np.stack([fitted(valid,w) for w in w_valid])
    # Pure exponential weights differ by only a constant at validation.
    if tune_floor is not None:
        t[7] = fitted(train,tune_floor)
    op = grid.transform(t)
    scores = []
    for a in grid.GRID:
        beta = grid.solve(t,op,a)
        beta[:,-1] = -1.
        scores.append(((beta@v)*beta).sum(axis=1))
    alpha = np.array(grid.GRID)[np.argmin(scores,axis=0)]
    result = grid.solve(combined,grid.transform(combined),alpha)
    return test[:,:-1]@result[:,:-1].T,alpha


def check(result,t):
    path = ft.OUT/f"learning/grid/{t}.parquet"
    old = pd.read_parquet(path,columns=ft.INDEX+ft.LABELS+["z_overall_partial_"+s+"_6" for s in ("3","5","all")])
    new = result.set_index(ft.INDEX).loc[old.set_index(ft.INDEX).index].reset_index()
    np.testing.assert_allclose(new[ft.LABELS],old[ft.LABELS],rtol=0,atol=1e-12)
    for key,tag in [("full","all"),("roll3","3"),("roll5","5")]:
        np.testing.assert_allclose((new[key]-new.actual_fisher_z)**2,old[f"z_overall_partial_{tag}_6"],atol=1e-9,rtol=0)
    return path


def run_target(p,spec,calendar,kind):
    if kind=="lag":
        cols = [spec.benchmark+"_rth_rc_"+k for k in ("d","w","m")]
        x = np.asarray(ft.core.correlation_to_fisher(p[cols]),float)
    else:
        d,_,cols = ft.matrices(p,spec)["brief"]
        if len(cols)!=25:
            raise ValueError("Wrong predictor set")
        x = d[cols].to_numpy(float)
    ft.core.validate_feature_columns(cols)
    end = spec.target_end_column or "forecast_date"
    dates = pd.DatetimeIndex(p.forecast_date)
    labels = pd.DatetimeIndex(p[end])
    y = p[spec.response_column].to_numpy(float)
    raw = design(x,y)
    chunks,logs = [],[]
    for fold in ft.CONF["folds"]:
        tr,va,te = ft.partitions(p,spec,fold)
        out = ft.frame(p,spec,te,fold["name"])
        out["end_date"] = p.loc[te,end]
        idx = tr.append(va)
        w = history(dates[idx],labels[idx],calendar,pd.Timestamp(fold["test_start"]))
        names = list(w)
        weights = np.zeros((len(names),len(p)))
        weights[:,idx] = np.stack(list(w.values()))
        for sector,a,b,k in [("pooled",tr,va,te),*local_blocks(p,tr,va,te,end)]:
            f = names.index("floor")
            assert f==7
            fit_w,valid_w = weights[:,a],weights[:,b]
            for ids,wx in ((a,fit_w),(b,valid_w)):
                age = calendar.searchsorted(dates[k].min())-calendar.get_indexer(dates[ids])
                wx[f] = .25+.75*np.exp2(-age/252.)
            delta = calendar.searchsorted(dates[b].min())-calendar.get_indexer(dates[a])
            tune_floor = .25+.75*np.exp2(-delta/252.)
            point,alpha = fit(raw[a],raw[b],raw[k],fit_w,valid_w,tune_floor)
            if sector=="pooled":
                out[names] = point*.75
            else:
                out.loc[k,names] += point*.25
            for i,name in enumerate(names):
                used = a[weights[i,a]>0]
                logs.append(dict(model=kind,target=spec.name,fold=fold["name"],sector=sector,rule=name,alpha=alpha[i],
                        first=dates[used].min(),last_label=labels[used].max(),train=len(used),
                        first_validation=dates[b].min(),last_valid_label=labels[b].max(),valid=len(b),
                        first_test=dates[k].min(),last_end=labels[k].max(),test=len(k)))
        out["mix"] = (out.full+out.roll3)/2
        if not np.isfinite(out[names+["mix"]]).all().all():
            raise ValueError("Nonfinite forecasts")
        chunks.append(out)
    result = pd.concat(chunks,ignore_index=True)
    if result.duplicated(ft.INDEX).any():
        raise ValueError("Duplicate test rows")
    path = DATA/kind/f"{spec.name}.parquet"
    ft.common.atomic_parquet(path,result)
    log = DEST/kind/f"{spec.name}.csv"
    ft.csv(log,logs)
    files = [path,log]
    if kind=="ridge":
        files.append(check(result,spec.name))
    print(kind,spec.name,len(result),flush=True)
    return files


def run():
    cal = ft.hist.target.DEFAULT_CALENDAR
    calendar = pd.DatetimeIndex([dt for dt,_,_ in ft.hist.price.load_calendar_records(cal)])
    files = [cal,ft.PROTOCOL,ft.PATHS.panel,ft.hist.OUTPUT,ft.hist.DENSE]
    for kind in ("ridge","lag"):
        p = ft.load() if kind=="ridge" else pd.read_parquet(ft.hist.DENSE)
        if p.forecast_date.max()>pd.Timestamp("2026-06-30") or p.stock.nunique()!=30:
            raise ValueError("Universe or end date changed")
        for spec in ft.core.target_specs():
            files.extend(run_target(p,spec,calendar,kind))
    ft.common.atomic_json(DEST/"control.json",dict(files={f.as_posix():ft.common.sha256_file(f) for f in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
