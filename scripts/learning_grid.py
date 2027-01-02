"""Balanced stock-width by history experiments on a common 25-predictor ridge model."""
from itertools import combinations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_transfer as ft
from scripts.industry_ridge import GRID
from scripts.industry_forecasts import WINDOWS

DEST,DATA = ft.ROOT/"learning",ft.OUT/"learning"
AGE = ("1","2","3","5","all")
WIDTH = (2,3,4,5,6)
MODELS = ("pooled","partial","separate")
SEED = 1741
REPS = 60


def assignments(seed=SEED):
    rng = np.random.default_rng(seed)
    groups, sizes = [], []
    for n in WIDTH:
        subsets = np.array(list(combinations(range(6),n)))
        reps = REPS if n<6 else 1
        if reps % len(subsets):
            raise ValueError("Unbalanced subset count")
        ids = np.tile(subsets,(reps//len(subsets),1))
        masks = np.zeros((reps,30),dtype=bool)
        for s in range(5):
            masks[np.arange(reps)[:,None],6*s+rng.permutation(ids)] = True
        groups.append(masks)
        sizes.extend([n]*reps)
    return np.vstack(groups),np.array(sizes)


def moments(x,y,stocks):
    """Uncentered per-stock sums allow exact train-only mean imputation after subsetting."""
    if not np.isfinite(y).all() or np.isinf(x).any():
        raise ValueError("Invalid training data")
    raw = np.column_stack((np.ones(len(y)),np.nan_to_num(x),np.isnan(x),y))
    return np.stack([a.T@a for a in (raw[stocks==k] for k in range(30))])


def transform(gram):
    """Map [1, observed X, missing flags, y] to [1, standardized X, y]."""
    n,cols,_ = gram.shape
    p = (cols-2)//2
    j = np.arange(1,p+1)
    count = gram[:,0,0,None]
    if (count<=0).any():
        raise ValueError("Empty training fit")
    seen = count-gram[:,0,p+j]
    mu = gram[:,0,j]/np.maximum(seen,1.)
    var = (gram[:,j,j]-mu*gram[:,0,j])/count
    inv = np.where(var>1e-14,1/np.sqrt(np.maximum(var,1e-14)),0.)
    op = np.zeros((n,cols,p+2))
    op[:,0,0],op[:,-1,-1] = 1.,1.
    op[:,0,j] = -mu*inv
    op[:,j,j] = inv
    op[:,p+j,j] = mu*inv
    return op


def solve(gram,op,alpha):
    normal = op.transpose(0,2,1)@gram@op
    lhs = normal[:,:-1,:-1].copy()
    ids = np.arange(1,lhs.shape[1])
    lhs[:,ids,ids] += gram[:,0,0,None]*np.asarray(alpha).reshape(-1,1)
    beta = np.linalg.solve(lhs,normal[:,:-1,-1:])
    return (op[:,:,:-1]@beta)[:,:,0]


def fit(train,valid,masks,grid=GRID):
    """Select alpha on prior validation SSE. Return coefficients in original coordinates."""
    unique, inverse = np.unique(masks,axis=0,return_inverse=True)
    def combine(stats):
        return (unique@stats.reshape(len(stats),-1)).reshape(-1,*stats.shape[1:])
    tr,va = combine(train),combine(valid)
    if (va[:,0,0]<=0).any():
        raise ValueError("Missing validation sample")
    op = transform(tr)
    scores = []
    for alpha in grid:
        coeff = solve(tr,op,alpha)
        coeff[:,-1] = -1.
        scores.append(np.einsum("ni,nij,nj->n",coeff,va,coeff))
    penalty = np.array(grid)[np.argmin(np.array(scores),axis=0)]
    beta = solve(tr+va,transform(tr+va),penalty)
    return beta[inverse],penalty[inverse]


def predict(x,coeff):
    return coeff[:,:-1]@np.column_stack((np.ones(len(x)),np.nan_to_num(x),np.isnan(x))).T


def aggregate(errors,included):
    """Stock-balanced expected loss, never an ensemble over draws."""
    result = {"overall":errors.mean(0)}
    for tag,keep in (("in",included),("out",~included)):
        den = keep.sum(0)
        if not den.any():
            continue
        if not (den>0).all() or not (den==den[0]).all():
            raise ValueError("Stock imbalance")
        result[tag] = np.where(keep,errors,0.).sum(0)/den
    return result


def width_losses(forecasts,z,rho,mask,stocks,sizes,age):
    cols,draws = {},[]
    for model,pred in forecasts.items():
        for scale,err in (("z",pred-z),("rho",np.tanh(pred)-rho)):
            loss = err**2
            for k in WIDTH:
                select = sizes==k
                keep = mask[select][:,stocks]
                for sample,values in aggregate(loss[select],keep).items():
                    cols[f"{scale}_{sample}_{model}_{age}_{k}"] = values
                if scale=="z":
                    by_draw = np.where(keep,loss[select],0.).sum(1)/keep.sum(1)
                    draws.extend(dict(history=age,model=model,width=k,draw=i,mse=v)
                                 for i,v in enumerate(by_draw))
    return cols,draws


def run_target(panel,spec,mask,sizes,stocks):
    data,_,cols = ft.matrices(panel,spec)["brief"]
    ft.core.validate_feature_columns(cols)
    if len(cols)!=25:
        raise ValueError("Changed price inputs")
    x = data[cols].to_numpy(float)
    y = data[spec.response_column].to_numpy(float)
    actual = data[spec.correlation_column].to_numpy(float)
    dates = panel.forecast_date
    end = panel[spec.target_end_column or "forecast_date"]
    parts,logs,draw_logs = [],[],[]
    for fold in ft.CONF["folds"]:
        name = fold["name"]
        if name not in WINDOWS:
            continue
        tr,va,te = (a.to_numpy() for a in ft.partitions(panel,spec,fold))
        origin = pd.Timestamp(fold["test_start"])
        frame = ft.frame(panel,spec,te,name).reset_index(drop=True)
        frame["end_date"] = end.iloc[te].to_numpy()
        if stocks[te].size%30 or not np.all(np.bincount(stocks[te])==len(te)//30):
            raise ValueError("Test stocks unequal")
        valid = moments(x[va],y[va],stocks[va])
        output = {}
        for age in AGE:
            start = pd.Timestamp(fold["train_start"]) if age=="all" else origin-pd.DateOffset(years=int(age))
            idx = tr[dates.iloc[tr].ge(start).to_numpy()]
            if end.iloc[idx].max()>=dates.iloc[va].min() or end.iloc[va].max()>=origin:
                raise ValueError("Invalid window")
            train = moments(x[idx],y[idx],stocks[idx])
            coeff,alpha = fit(train,valid,mask)
            pool = predict(x[te],coeff)
            local = np.empty_like(pool)
            sep_alpha = []
            for sector in range(5):
                ids = slice(sector*6,sector*6+6)
                g = stocks[te]//6==sector
                sb,sa = fit(train[ids],valid[ids],mask[:,ids])
                local[:,g] = predict(x[te[g]],sb)
                sep_alpha.append(sa)
            predictions = {"pooled":pool,"separate":local,"partial":.75*pool+.25*local}
            vals,records = width_losses(predictions,y[te],actual[te],mask,stocks[te],sizes,age)
            output.update(vals)
            draw_logs.extend(dict(r,fold=name,test=len(te)) for r in records)
            ntr,nva = mask@train[:,0,0],mask@valid[:,0,0]
            for k in WIDTH:
                sub = sizes==k
                logs.append(dict(fold=name,history=age,width=k,draws=sub.sum(),
                    earliest=dates.iloc[idx].min(),last_train_label=end.iloc[idx].max(),
                    first_validation=dates.iloc[va].min(),last_validation_label=end.iloc[va].max(),
                    first_test=dates.iloc[te].min(),last_test_label=end.iloc[te].max(),
                    min_train_rows=ntr[sub].min(),max_train_rows=ntr[sub].max(),validation_rows=nva[sub][0],
                    median_pooled_alpha=np.median(alpha[sub]),median_separate_alpha=np.median(np.array(sep_alpha)[:,sub])))
        loss = pd.DataFrame(output)
        if not np.isfinite(loss).all().all():
            raise ValueError("Loss gap")
        parts.append(pd.concat([frame,loss],axis=1))
        print(spec.name,name,len(te),flush=True)
    out = pd.concat(parts,ignore_index=True)
    reference = pd.read_parquet(ft.OUT/f"industry/{spec.name}.parquet")
    pd.testing.assert_frame_equal(out[ft.INDEX+ft.LABELS].sort_values(ft.INDEX).reset_index(drop=True),
                                   reference[ft.INDEX+ft.LABELS].sort_values(ft.INDEX).reset_index(drop=True),
                                   check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    path = DATA/f"grid/{spec.name}.parquet"
    ft.common.atomic_parquet(path,out)
    ft.csv(DEST/f"grid/{spec.name}_fits.csv",logs)
    ft.csv(DEST/f"grid/{spec.name}_draws.csv",draw_logs)
    return path


def run():
    panel = ft.load()
    keys = panel[["sector","stock"]].drop_duplicates().sort_values(["sector","stock"]).reset_index(drop=True)
    if keys.stock.nunique()!=30 or not keys.groupby("sector").size().eq(6).all() or panel.forecast_date.max()>pd.Timestamp("2026-06-30"):
        raise ValueError("Changed data")
    stocks = pd.Index(keys.stock).get_indexer(panel.stock)
    mask,sizes = assignments()
    choices = pd.DataFrame(mask.astype(int),columns=keys.stock)
    choices.insert(0,"width",sizes)
    choices.insert(1,"draw",choices.groupby("width").cumcount())
    ft.csv(DEST/"grid/assignments.csv",choices)
    files = [ft.PATHS.panel,ft.PROTOCOL,ft.hist.OUTPUT,DEST/"grid/assignments.csv"]
    for spec in ft.core.target_specs():
        files.append(run_target(panel,spec,mask,sizes,stocks))
    ft.common.atomic_json(DEST/"grid/audit.json",dict(grid=list(GRID),seed=SEED,
                          files={f.as_posix():ft.common.sha256_file(f) for f in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
