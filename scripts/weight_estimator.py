"""Case-weighted version of the fixed shallow-tree and linear 1A estimators."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import enet_path, lasso_path
from sklearn.preprocessing import StandardScaler

from scripts import learning_native as native

CONF, TREE, core = native.CONF, native.TREE, native.core


def median(x,w):
    keep = np.isfinite(x) & (w>0)
    if not keep.any():
        return 0.
    a = x[keep]
    order = np.argsort(a)
    cw = np.cumsum(w[keep][order])
    mid = cw[-1]*.5
    left,right = cw.searchsorted(mid),cw.searchsorted(mid,side="right")
    return (a[order[left]]+a[order[right]])*.5


def preprocess(x,z,w):
    """Fit a weighted imputer and scaler on x. Transform z with the fitted values."""
    if len(w)!=len(x) or np.any(w<=0) or not np.isfinite(w).all():
        raise ValueError("Weights must be positive after removing unused rows")
    x,z = x.copy(),z.copy()
    xm,zm = np.isnan(x),np.isnan(z)
    for j in np.flatnonzero(xm.any(0)|zm.any(0)):
        fill = median(x[:,j],w)
        x[xm[:,j],j] = z[zm[:,j],j] = fill
    scaler = StandardScaler().fit(x,sample_weight=w)
    return scaler.transform(x),scaler.transform(z)


def choose_linear(x,y,z,v,w,u,short):
    """Use mean-one weights in sklearn's unweighted regularization paths."""
    avg = np.average(y,weights=w)
    scale = np.sqrt(w/w.mean())
    X = np.asfortranarray(x*scale[:,None])
    Y = (y-avg)*scale
    ratios = CONF["elastic_net_l1_ratio_grid"] if short else [1.]
    choices = []
    def sweep(values):
        alphas = np.array(sorted(set(values),reverse=True))
        for r in ratios:
            params = dict(alphas=alphas,precompute=True,max_iter=100000,return_n_iter=True)
            result = enet_path(X,Y,l1_ratio=r,**params) if short else lasso_path(X,Y,**params)
            levels,coef,_,iters = result
            scores = np.average((z@coef + avg-v[:,None])**2,axis=0,weights=u)
            choices.extend((float(s),float(a),float(r),int(it)) for s,a,it in zip(scores,levels,iters))
    grid = CONF["linear_alpha_grid"]
    sweep(grid)
    alpha = min(choices,key=lambda c:c[0])[1]
    if np.isclose(alpha,min(grid)):
        sweep([min(grid)/10,min(grid)/3])
    elif np.isclose(alpha,max(grid)):
        sweep([max(grid)*3,max(grid)*10])
    error,a,r,it = min(choices)
    if it>=100000 or not np.isfinite(error):
        raise ValueError("Invalid selected regularization path")
    return dict(alpha=a,**({"l1_ratio":r} if short else {}))


def linear(x,y,z,w,short,params):
    m = core.linear_pipeline("elastic_net" if short else "lasso",**params).named_steps["model"]
    m.fit(x,y,sample_weight=w)
    if m.n_iter_>=m.max_iter:
        raise ValueError("Final linear model did not converge")
    return m.predict(z)


def tree(x,y,w,n,valid=None):
    m = native.rung.xgb_model(native.PARAMS,n_estimators=n,device="cpu",
           early_stopping_rounds=None if valid is None else TREE["early_stopping_rounds"])
    m.set_params(n_jobs=1)
    opts = {} if valid is None else dict(eval_set=[valid[:2]],sample_weight_eval_set=[valid[2]])
    m.fit(x,y,verbose=False,sample_weight=w,**opts)
    return m


def fit(train,valid,test,cols,label,w,u,short,hold=None):
    """Predict validation rows with training data only. Then refit and predict the test rows.

    Input frames must already exclude zero weights. Use the original unweighted paths
    for the equal-weight endpoints and hard selection to preserve exact reproducibility.
    """
    if not (len(train)==len(w) and len(valid)==len(u) and len(train)>0 and len(valid)>0
            and np.isfinite(w).all() and np.isfinite(u).all() and min(w.min(),u.min())>0):
        raise ValueError("Missing or invalid sample weights")
    uniform = (w==1).all() and (u==1).all()
    kind = "elastic_net" if short else "lasso"
    y = train[label].to_numpy(float)
    v = valid[label].to_numpy(float)
    x,z = train[cols].to_numpy(float),valid[cols].to_numpy(float)
    if uniform:
        params = native.base.penalty(train,valid,cols,label,kind)
        lin = core.fit_predict_linear(kind,train,valid,cols,label,params)[0]
    else:
        xt,xv = preprocess(x,z,w)
        params = choose_linear(xt,y,xv,v,w,u,short)
        lin = linear(xt,y,xv,w,short,params)
    prior = lin
    ts,n = 0.,0
    if short:
        if uniform:
            tr = native.tree(train,cols,label,TREE["n_estimators"],valid)
        else:
            tr = tree(train[cols],y,w,TREE["n_estimators"],(valid[cols],v,u))
        n = int(tr.best_iteration)+1
        tv = tr.predict(valid[cols])
        ts = min(TREE["ensemble_weights_on_xgboost"],
                 key=lambda k:np.average((k*tv+(1-k)*lin-v)**2,weights=u))
        prior = ts*tv+(1-ts)*lin
    meta = dict(alpha=params["alpha"],ratio=params.get("l1_ratio",1.),trees=n,tree_weight=ts)
    full = pd.concat([train,valid],ignore_index=True)
    fullw = np.concatenate([w,u])
    response = full[label].to_numpy(float)
    scaled,models = None,{}
    def predict(rule):
        nonlocal scaled
        h = rule["tree_weight"]
        value = np.zeros(len(test))
        if h<1:
            p = dict(alpha=rule["alpha"],**({"l1_ratio":rule["ratio"]} if short else {}))
            key = tuple(p.values())
            if key not in models:
                if uniform:
                    models[key] = core.fit_predict_linear(kind,full,test,cols,label,p)[0]
                else:
                    if scaled is None:
                        scaled = preprocess(full[cols].to_numpy(float),test[cols].to_numpy(float),fullw)
                    models[key] = linear(scaled[0],response,scaled[1],fullw,short,p)
            value += (1-h)*models[key]
        if h>0:
            count = int(rule["trees"])
            if count not in models:
                boosted = (native.tree(full,cols,label,count) if uniform
                           else tree(full[cols],response,fullw,count))
                models[count] = boosted.predict(test[cols])
            value += h*models[count]
        return value
    return prior,predict(meta),meta,None if hold is None else predict(hold)
