"""Matched evaluation of all residual corrections on the previous research forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev, residual_models as m, residual_profile as r
from scripts.forecast_transfer import INDEX, csv, common

SHOCK = pd.Timestamp("2025-04-07")
LEVELS = ["deviation", "vix", "vix_jump", "market_move", "market_abs"]
SOURCES = ("levels","breadth","updates","gap")


def shock_window(p):
    return p.forecast_date.le(SHOCK) & p.end_date.ge(SHOCK)


def add_compact(p, omit=False):
    """Out-of-sample slope models. Omit option is a retrospective sensitivity only."""
    additional = pd.DataFrame({"compact":p.baseline, "compact_market":p.baseline})
    audit = []
    for fold in r.FOLDS[1:]:
        train = p.fold.lt(fold) & ~p.extended
        if omit:
            train &= ~shock_window(p)
        test = p.fold.eq(fold) & ~p.extended
        end, first = p.end_date[train].max(), p.forecast_date[p.fold.eq(fold)].min()
        if not end < first:
            raise ValueError("Invalid training outcomes")
        x = p[LEVELS[1:]].copy()
        x["deviation"] = m.within(p,train,"baseline")
        y = (p.actual_fisher_z-p.baseline).to_numpy()
        for name, columns in [("compact",LEVELS),("compact_market",LEVELS[1:])]:
            change, beta = m.ridge_correction(x[columns],y,train.to_numpy(),test.to_numpy())
            additional.loc[test,name] += change
            audit.append(dict(target=p.target.iat[0],fold=fold,model=name,omit=omit,
                               train=train.sum(),last_label=end,first_test=first,
                               **dict(zip(columns,beta))))
    return additional, audit


def repeated(p, col, folds=r.FOLDS):
    """Act only on consistent within-sector bias across two disjoint histories."""
    result = p[col].copy()
    audit = []
    for fold in folds[1:]:
        start = p.loc[p.fold.eq(fold),"forecast_date"].min()
        train = p[p.fold.lt(fold)]
        if not train.end_date.max() < start:
            raise ValueError("Immature bias training")
        def block(df):
            dates = df.forecast_date.drop_duplicates().sort_values().tail(55)
            if len(dates) != 55:
                raise ValueError("Two complete trailing blocks required")
            return df[df.forecast_date.isin(dates)]
        late = block(train)
        early = block(train[train.end_date.lt(late.forecast_date.min())])
        def diff(df):
            x = df[~df.extended]
            err = x[col]-x.actual_fisher_z
            group = err.groupby([x.forecast_date,x.sector])
            # A date with only one available stock cannot identify a local departure.
            net = (err-group.transform("mean")).where(group.transform("size").ge(2))
            means = net.groupby(x.stock).agg(["mean","count"])
            return means["mean"].where(means["count"].ge(30))
        a, b = diff(early), diff(late)
        a,b = a.align(b)
        shift = (-.5*np.sign(a)*np.minimum(a.abs(),b.abs())).where(a*b>0,0.)
        adjust = p.fold.eq(fold) & ~p.extended
        result[adjust] += p.stock[adjust].map(shift).fillna(0.)
        for stock, amount in shift.items():
            audit.append(dict(target=p.target.iat[0], fold=fold, reference=col, stock=stock,
                              earlier_end=early.end_date.max(), later_start=late.forecast_date.min(),
                              later_end=late.end_date.max(), first_test=start, earlier=a[stock],
                              later=b[stock], shift=amount))
    return result, audit


def collect(t, ctx):
    p = r.prepare(t,ctx)
    names, paths = [], []
    for source in SOURCES:
        path = r.OUTPUT/source/f"{t}.parquet"
        q = pd.read_parquet(path)
        if not p[INDEX].equals(q[INDEX]) or not p.baseline.equals(q.baseline):
            raise ValueError(f"Unmatched {source} predictions for {t}")
        columns = [k for k in q if k not in [*INDEX,"baseline"]]
        if set(p).intersection(columns):
            raise ValueError("Duplicate candidate")
        names += columns
        paths.append(path)
        p = pd.concat([p,q[columns]],axis=1)
    added, coefs = add_compact(p)
    p = pd.concat([p,added],axis=1)
    names.extend(added.columns)
    if t.startswith("t1"):
        p["combined"] = p.upd_hier + (p.gap_past-p.baseline)
    else:
        p["combined"] = p.baseline + .75*((p.compact-p.baseline)+(p.upd_reversal-p.baseline))
    names.append("combined")
    p["repeated"], audit = repeated(p,"baseline")
    p["repeated_combined"], extra = repeated(p,"combined")
    names.extend(["repeated","repeated_combined"])
    csv(r.RESULTS/"repeated"/f"{t}.csv",audit+extra)
    if (not np.isfinite(p[names]).all().all() or
            not p.loc[p.extended,names].eq(p.baseline[p.extended],axis=0).all().all()):
        raise ValueError("Missing prediction or protection breached")
    return p, names, paths, coefs


def pairs(target):
    versus = [("repeated_combined","combined"),
              ("upd_hier","upd_stale"),("upd_reversal","upd_reverse_stale"),
              ("upd_reversal","upd_reverse_local"),("risk_joint","risk_stale"),
              ("breadth_joint","breadth_stale"),("gap_fixed","gap_wrong"),
              ("compact","slope_within"),("compact","compact_market"),
              ("risk_interact","risk_joint"),("compact","risk_interact")]
    if target.startswith("t1"):
        versus.extend([("combined","upd_hier"),("combined","gap_past")])
    else:
        versus.extend([("combined","compact"),("combined","upd_reversal")])
    return versus


def sensitivity(p, names):
    """Score omissions without using them in forecast construction."""
    masks = [("calendar","open",~p.extended),("calendar","protected",p.extended),
             ("shock","without_apr7",~shock_window(p)),("shock","apr7_only",shock_window(p)),
             ("shock","without_april",~(p.forecast_date.lt("2025-05-01") & p.end_date.ge("2025-04-01")))]
    for col in ["fold","sector","stock"]:
        for val in p[col].unique():
            masks.append(("omit_"+col,val,p[col].ne(val)))
    for k, vals in r.groups(p).items():
        if k in ["all","phase","earnings"]:
            continue
        for v in np.unique(vals):
            masks.append((k,v,vals==v))
    if p.target.iat[0].startswith("t2"):
        pos = r.protect.cal.cal.sessions().get_indexer(p.forecast_date)
        masks += [("phase",str(i),pos % 5 == i) for i in range(5)]
    errors = p[["baseline",*names]].sub(p.actual_fisher_z,axis=0)
    loss = errors**2
    total = loss.baseline.sum()
    records = []
    for k,v,mask in masks:
        if not np.any(mask):
            continue
        b, s = errors[mask].mean(), loss[mask].sum()
        records.append(pd.DataFrame(dict(target=p.target.iat[0],group=k,value=v,
                         rows=int(mask.sum()),dates=p.forecast_date[mask].nunique(),model=names,
                         gain=100*(1-s[names].values/s.baseline),
                         contribution_pp=100*(s.baseline-s[names].values)/total,
                         ref_rmse=np.sqrt(s.baseline/mask.sum()),rmse=np.sqrt(s[names].values/mask.sum()),
                         ref_bias=b.baseline,bias=b[names].values)))
    return pd.concat(records, ignore_index=True)


def evaluate(t, ctx):
    p, names, files, coef = collect(t,ctx)
    prediction = p[[*INDEX,"target","end_date","extended","actual_fisher_z","actual_correlation",
                    "baseline",*names]]
    path = r.OUTPUT / f"{t}.parquet"
    common.atomic_parquet(path,prediction)
    files.append(path)
    later = p[p.fold.ne(r.FOLDS[0])]
    cases = [(n,"baseline") for n in names]
    groups = {"search":cases, "paired":pairs(t)}
    main, met = ev.evaluate(later,groups,"later")
    full, histories = ev.evaluate(p,{"search":cases},"all")
    open_only, available = ev.evaluate(later[~later.extended],{"search":cases},"open")
    if later[~later.extended].forecast_date.nunique()!=later.forecast_date.nunique():
        raise ValueError("Open-only scoring lost dates")
    # Refit after deleting shock-containing training outcomes. Use only as a diagnostic.
    special, more = add_compact(p, omit=True)
    if t.startswith("t2"):
        sessions = r.protect.cal.cal.sessions()
        last_close = sessions.get_indexer(p.forecast_date)-1
        previous_shock = np.isin(last_close, sessions.get_indexer(p.end_date[shock_window(p)]))
        reverse = (p.upd_reversal-p.baseline).mask(previous_shock,0.)
        special["combined_without_shock"] = p.baseline + .75*(special.compact-p.baseline+reverse)
    without = p[["fold","forecast_date","end_date","actual_fisher_z","actual_correlation","baseline"]].join(special)
    without = without[without.fold.ne(r.FOLDS[0]) & ~shock_window(without)]
    # Omission deliberately breaks contiguous time. Only use point estimates.
    alt = []
    for key,d in [("pooled",without),*list(without.groupby("fold"))]:
        for name in special.columns:
            for scale in ["z","rho"]:
                def err(col):
                    if scale=="z":
                        return d[col]-d.actual_fisher_z
                    return np.tanh(d[col])-d.actual_correlation
                alt.append(dict(target=t,fold=key,scale=scale,model=name,rows=len(d),
                                gain=100*(1-err(name).pow(2).sum()/err("baseline").pow(2).sum())))
    scores = pd.concat([main,open_only,full],ignore_index=True)
    print(t, main.query("scale=='z' and family=='search'").nlargest(5,"gain")[
        ["model","gain","lo","hi","sim_lo","wins"]].round(4).to_string(index=False),flush=True)
    return (scores, pd.concat([met, available, histories]), sensitivity(later,names),
            pd.DataFrame(alt),pd.DataFrame(coef+more), files)


def main():
    files = r.sources()
    ctx = r.context()
    results = [evaluate(t,ctx) for t in r.TARGETS]
    for i, name in enumerate(["scores","metrics","sensitivity","omit_april7","compact_fits"]):
        csv(r.RESULTS / f"{name}.csv",pd.concat([x[i] for x in results],ignore_index=True))
    files.update({path.as_posix():common.sha256_file(path) for item in results for path in item[-1]})
    common.atomic_json(r.RESULTS / "audit.json", files)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
