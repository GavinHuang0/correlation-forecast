"""Date-level scoring, block uncertainty and timing diagnostics for market alerts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev
from scripts.jump_models import OUTPUT, RESULTS, DATE, CUTOFFS, features, panel, csv

PRIMARY = [("price","rate"),("calendar","price"),("pre","price"),("reaction","pre"),
           ("reaction","price"),("counts","price"),("text","counts"),("control","reaction"),
           ("flags","control"),("macro","flags"),("macro","control"),("news","control"),
           ("full","control"),("full","stale"),("full","price")]
CHECKS = [("schedule","full"),("late","full"),("route","late"),("flan","route"),("flan","late"),
          ("lag","price"),("gap","price"),("gap_cal","gap"),("gap_news","gap"),
          ("scaled","reaction"),("releases","reaction"),("scaled_all","releases"),
          ("releases","price"),("scaled_all","price"),("joint","price"),("fed","price")]
TRANSFER = [("overnight","price"),("overnight_cal","overnight"),("overnight_news","overnight")]


def samples(d,h):
    april = pd.Timestamp("2025-04-07")
    masks = {"all":d.fold.ge(9),"after_2024H1":d.fold.gt(9),"omit_2025H1":d.fold.ne(11),
             "omit_Apr7":~(d[DATE].le(april)&d.end_date.ge(april)),
             "jumps":d.jump_event.eq(1),"quiet":d.jump_event.eq(0)}
    for f in sorted(d.fold.unique()):
        masks[f"fold_{f:02d}"] = d.fold.eq(f)
    if h==5:
        for i in range(5):
            masks[f"phase_{i}"] = (d.session%5).eq(i)
    return masks


def episode_ids(d,h):
    """Merge overlapping positive windows, or consecutive one-session positives."""
    pos = d[d.jump_event.eq(1)]
    return pos.session.diff().gt(max(1,h-1)).cumsum().add(1)


def alerts(y, flag):
    flag = np.asarray(flag,dtype=bool)
    hit = int(y[flag].sum())
    n = int(flag.sum())
    return dict(alarms=n,hits=hit,false_alarms=n-hit,misses=int(y.sum())-hit,
                precision=hit/n if n else np.nan,capture=hit/y.sum() if y.sum() else np.nan,
                false_positive_rate=(n-hit)/(len(y)-y.sum()) if len(y)>y.sum() else np.nan)


def metrics(h,d,kind,y,pred):
    rows = []
    for name, p in pred.items():
        row = dict(horizon=h,kind=kind,model=name,dates=len(y),actual=y.mean(),predicted=p.mean(),
                   loss=np.mean((p-y)**2))
        if kind!="mean":
            row.update(auc=roc_auc_score(y,p),ap=average_precision_score(y,p))
            row.update(alerts(y,p>=.2))
            # Equal retrospective budgets, stable chronological tie break.
            top = p.rank(method="first",ascending=False).le(int(np.ceil(len(p)*.1)))
            row.update({"top_"+k:v for k,v in alerts(y,top).items()})
        rows.append(row)
    return rows


def ranking(d,h,one):
    rows, drift = [], []
    eligible = d.fold.gt(9)
    y = d.jump_event
    ids = episode_ids(d[eligible],h)
    first = ids.index[~ids.duplicated()]
    early = []
    for _, origins in d.loc[ids.index].groupby(ids):
        shocks = one[one[DATE].between(origins[DATE].min(),origins.end_date.max()) & one.jump_event.eq(1)]
        ahead = shocks.session.min()-origins.session
        if ahead.between(1,h-1).any():
            early.append(origins.index[ahead.between(1,h-1)])
    for kind in ("jump","tail"):
        for model in features(h):
            p = d[kind+"_"+model]
            threshold = p.shift(1).rolling(63).quantile(.9)
            if threshold[eligible].isna().any():
                raise ValueError("Incomplete probability history")
            num,den = 0,0
            for f, idx in d.groupby("fold").groups.items():
                label, pred = y.loc[idx], p.loc[idx]
                pairs = label.sum()*(len(label)-label.sum())
                auc = roc_auc_score(label,pred) if pairs else np.nan
                if pairs:
                    num += auc*pairs
                    den += pairs
                drift.append(dict(horizon=h,kind=kind,model=model,fold=f,dates=len(idx),jumps=label.sum(),
                        observed=label.mean(),forecast=pred.mean(),auc=auc,brier=((pred-label)**2).mean()))
            for test, flag in (("fixed",p.ge(.2)),("trailing",p.gt(threshold))):
                rows.append(dict(horizon=h,kind=kind,model=model,threshold=test,
                         auc_all=roc_auc_score(y,p),auc_within=num/den,dates=eligible.sum(),
                         jumps=y[eligible].sum(),episodes=len(first),first=flag.loc[first].sum(),
                         lead_possible=len(early),strictly_early=sum(flag.loc[ix].any() for ix in early),
                         **alerts(y[eligible],flag[eligible])))
    return rows,drift


def paired(d,h,kind,loss):
    sizes = tuple(d.groupby("fold").size())
    sums = loss.to_numpy()
    boot, longer = ev.weights(sizes)@sums, ev.weights(sizes,20)@sums
    checks, details = [], []
    for family, pairs in (("primary",PRIMARY),("checks",CHECKS),("transfer",TRANSFER)):
        m, r = zip(*pairs)
        a,b = (loss.columns.get_indexer(cols) for cols in (m,r))
        if min(a.min(),b.min())<0:
            raise ValueError("Missing comparison")
        def gain(x):
            return 100*(1-x[...,a]/x[...,b])
        point, draws = gain(sums.sum(0)), gain(boot)
        lo, hi = np.percentile(draws,[2.5,97.5],axis=0)
        sim_lo, sim_hi = ev.simultaneous(point,draws)
        lo20, hi20 = np.percentile(gain(longer),[2.5,97.5],axis=0)
        wins = (gain(loss.groupby(d.fold).sum().to_numpy())>0).sum(0)
        checks.append(pd.DataFrame(dict(horizon=h,kind=kind,family=family,model=m,reference=r,
             gain=point,lo=lo,hi=hi,sim_lo=sim_lo,sim_hi=sim_hi,lo20=lo20,hi20=hi20,wins=wins)))
        if kind not in ("jump","mean","tail"):
            continue
        for sample, mask in samples(d,h).items():
            val = sums[mask].mean(axis=0)
            details.append(pd.DataFrame(dict(horizon=h,kind=kind,model=m,reference=r,
                        sample=sample,dates=mask.sum(),jumps=d.jump_event[mask].sum(),
                        loss=val[a],ref_loss=val[b],gain=gain(val))))
    return pd.concat(checks),pd.concat(details) if details else None


def rules(d):
    major = d.release_major_today.eq(1)
    gap, resp, news = d.warn_gap,d.warn_response,d.warn_news
    return dict(all_dates=d.fold.ge(9),major=major,no_major=~major,cpi=d.cal_cpi.eq(1),
                jobs=d.cal_jobs.eq(1),ppi=d.cal_ppi.eq(1),post_fed=d.cal_fed_prev.eq(1),
                fed_schedule=d.sched_fed.eq(1),gap=gap,response=resp,news=news,
                gap_news=gap&news,gap_no_news=gap&~news,major_gap=major&gap,
                response_news=resp&news,major_response=major&resp,other_response=~major&resp,
                major_no_response=major&~resp)


def timing(d,h,one):
    ids = episode_ids(d,h)
    rows, episodes = [], []
    for n, e in d.loc[ids.index].groupby(ids):
        subset = one[one[DATE].between(e[DATE].min(),e.end_date.max()) & one.jump_event.eq(1)]
        shock = subset.session.min()
        episodes.append(dict(horizon=h,episode=n,start=e[DATE].min(),end=e.end_date.max(),
             origins=len(e),max_change=e.change.max(),first_daily_jump=subset[DATE].min(),
             sessions_to_first=shock-e.session.min(),max_full=e.jump_full.max(),first_full=e.jump_full.iloc[0],
             first_price=e.jump_price.iloc[0],first_gap=e.warn_gap.iloc[0],
             first_news=e.warn_news.iloc[0],first_major=e.release_major_today.iloc[0]))
    starts = ids.index[~ids.duplicated()]
    flags = {"direct_"+m:d["jump_"+m].ge(.2) for m in features(h)}
    flags.update({"tail_"+m:d["tail_"+m].ge(.2) for m in features(h)})
    flags.update(rules(d))
    inclusions = samples(d,h)
    for name, mask in flags.items():
        hit = mask.loc[ids.index]
        before, morning, possible = 0,0,0
        for rec in episodes:
            lead = rec["sessions_to_first"]
            if np.isnan(lead):
                continue
            possible += int(lead>0)
            pos = ids[ids.eq(rec["episode"])].index
            diff = d.session.loc[pos] - d.session.loc[pos[0]]
            before += int((hit.loc[pos] & diff.lt(lead) & (diff+h>lead)).any())
            morning += int((hit.loc[pos] & diff.eq(lead)).any())
        for sample in ("all","omit_2025H1","after_2024H1","omit_Apr7"):
            incl = inclusions[sample]
            row = dict(horizon=h,rule=name,sample=sample,dates=incl.sum(),
                       **alerts(d.jump_event[incl],mask[incl]))
            if sample=="all":
                row.update(episodes=len(starts),first=mask.loc[starts].sum(),
                       any_hit=hit.groupby(ids).max().sum(),lead_possible=possible,
                       strictly_early=before,on_first_daily_jump=morning)
            rows.append(row)
    return rows, episodes


def run():
    scores, summary, checks, warnings, cases, daily = [], [], [], [], [], []
    ranks, drift = [], []
    one = pd.read_parquet(OUTPUT/"alarms1.parquet")
    context = ["release_major_today","cal_cpi","cal_jobs","cal_ppi","cal_fed_prev","sched_fed",
               "gap_abs","resp_abs_spy","warn_gap","warn_response","warn_news","n_count",
               "diff_stress","diff_trade"]
    for h in (1,5):
        d = pd.read_parquet(OUTPUT/f"alarms{h}.parquet").merge(panel(h)[[DATE,*context]],on=DATE,validate="1:1")
        if len(d)!=(625 if h==1 else 605) or not d[DATE].is_monotonic_increasing:
            raise ValueError("Changed test calendar")
        for kind in [*CUTOFFS,"mean","tail"]:
            y = d.actual if kind=="mean" else d[("jump" if kind=="tail" else kind)+"_event"]
            preds = d[[kind+"_"+name for name in features(h)]].copy()
            preds.columns = list(features(h))
            summary.extend(metrics(h,d,kind,y,preds))
            sc, ch = paired(d,h,kind,preds.sub(y,axis=0).pow(2))
            scores.append(sc)
            if ch is not None:
                checks.append(ch)
        stats, eps = timing(d,h,one)
        rh, dh = ranking(d,h,one)
        ranks.extend(rh)
        drift.extend(dh)
        warnings.extend(stats)
        cases.extend(eps)
        sub = d[[DATE,"end_date","prior5","actual","change","jump_event",*context,
                 "jump_price","jump_reaction","jump_control","jump_full","jump_scaled_all",
                 "tail_reaction","mean_price","mean_reaction","mean_full"]].copy()
        sub["horizon"] = h
        sub["episode"] = episode_ids(d,h)
        daily.append(sub)
    for name, data in {"market_scores":pd.concat(scores),"market_metrics":summary,
            "sensitivity":pd.concat(checks),"warnings":warnings,"episodes":cases,"daily":pd.concat(daily),
            "ranking":ranks,"drift":drift}.items():
        csv(RESULTS/f"{name}.csv",data)
    print(pd.DataFrame(warnings).query("sample=='all' and rule in ('direct_full','direct_price','gap','response','news','major_response')").to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
