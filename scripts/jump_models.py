"""Walk-forward probabilities and mean correlation forecasts, one observation per date."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from scripts.jump_targets import DATE, PRICE, OUTPUT, RESULTS, common, csv, half

SEMANTIC = Path("data/features/news_semantic/massive_v4/flan_w17_soft_route/daily_soft_route.parquet")
LLM = ["lsoft_common_event_macro_market_joint_mass","lsoft_common_event_policy_corporate_joint_mass",
       "lsoft_score_other_or_unclear_mass"]
CAL = ["cal_cpi","cal_jobs","cal_ppi","cal_other","cal_fed_prev","cal_recent"]
PRE = ["spy_overnight","abs_overnight","pre_abs_spy","pre_breadth","pre_size","pre_n"]
MOVE = ["resp_abs_spy","resp_spy","resp_breadth","resp_size","resp_n"]
INTER = ["major_abs_spy","major_size"]
COUNT = ["n_volume","n_spy","n_afterclose","n_length"]
TEXT = ["n_macro","n_trade","n_stress","n_fresh","n_riskoff","n_surprise"]
CONTROLS = PRICE + PRE + MOVE + COUNT
ADDED = CAL + INTER + TEXT
TOPICS = ["macro","trade","stress","fresh","title"]
SHARES = ["diff_"+t for t in TOPICS]
DAILY = RESULTS/"news/daily.csv"
CUTOFFS = {"jump":.15,"small":.10,"large":.20,"cross":.15}
META = [DATE,"end_date","session","fold","prior5","actual","change","cross_prior","cross_actual","cross_change"]


def features(h):
    schedule = ["sched_fed","sched_late"] + (["sched_major_next4","sched_fed_next4"] if h==5 else [])
    late = PRICE + PRE + MOVE + CAL + INTER + [c+"_0900" for c in COUNT+TEXT]
    full = CONTROLS + ADDED
    return dict(rate=[], price=PRICE, pre=PRICE+PRE, reaction=PRICE+PRE+MOVE,
                calendar=PRICE+CAL, counts=PRICE+COUNT, text=PRICE+COUNT+TEXT,
                control=CONTROLS, flags=CONTROLS+CAL, macro=CONTROLS+CAL+INTER,
                news=CONTROLS+TEXT, full=full, stale=CONTROLS+["old_"+c for c in ADDED],
                schedule=full+schedule, late=late, route=late+["lsoft_selected_assignment_count"],
                flan=late+["lsoft_selected_assignment_count"]+LLM,
                lag=PRICE+["lag_major","lag_fed"], gap=PRICE+["gap_abs"],
                gap_cal=PRICE+["gap_abs"]+CAL, gap_news=PRICE+["gap_abs"]+SHARES,
                scaled=PRICE+PRE+MOVE+SHARES, releases=PRICE+PRE+MOVE+CAL+INTER,
                scaled_all=PRICE+PRE+MOVE+CAL+INTER+SHARES,
                joint=PRICE+["warn_joint"], fed=PRICE+["sched_fed"],
                overnight=PRICE+PRE[:2], overnight_cal=PRICE+PRE[:2]+CAL,
                overnight_news=PRICE+PRE[:2]+SHARES)


def unusual(series):
    return series.gt(series.shift().rolling(20).quantile(.9))


def add_relative(universe, daily):
    if not np.array_equal(universe[DATE],daily[DATE]) or not np.array_equal(universe.n_count,daily.n_count):
        raise ValueError("Daily news counts disagree")
    shares = (daily[TOPICS]+1).div(2+daily.n_count,axis=0)
    universe[SHARES] = shares - shares.shift().rolling(20).mean()
    universe["gap_abs"] = (universe.spy_overnight+universe.resp_spy).abs()
    universe["warn_gap"] = unusual(universe.gap_abs)
    universe["warn_response"] = unusual(universe.resp_abs_spy)
    universe["warn_news"] = unusual(shares[["trade","stress","title"]].mean(axis=1))
    universe["warn_joint"] = universe.warn_news & universe.warn_gap
    return universe


def panel(h):
    universe = pd.read_parquet(OUTPUT/"market1.parquet", columns=[DATE])
    universe["session"] = np.arange(len(universe))
    for name in ("calendar","response","news"):
        universe = universe.merge(pd.read_parquet(OUTPUT/f"{name}.parquet"),how="left",on=DATE,validate="1:1")
    universe = add_relative(universe,pd.read_csv(DAILY,parse_dates=[DATE]))
    soft = pd.read_parquet(SEMANTIC,columns=[DATE,"stock","lsoft_selected_assignment_count",*LLM])
    soft[DATE] = pd.to_datetime(soft[DATE])
    if soft.duplicated([DATE,"stock"]).any() or not soft.groupby(DATE).size().eq(30).all():
        raise ValueError("Language model coverage changed")
    soft = soft.drop(columns="stock").set_index(DATE).fillna(0.).groupby(level=0).mean()
    universe = universe.join(soft,on=DATE,validate="1:1")
    for x in ("abs_spy","size"):
        universe["major_"+x] = universe.release_major_today * universe["resp_"+x]
    # Lag before filtering out the starts at the ends of half-years.
    universe = universe.join(universe[ADDED+PRE].shift(20).add_prefix("old_"))
    if not universe.forecast_date.is_monotonic_increasing or not universe.n_available.all():
        raise ValueError("Calendar or news gap")
    d = pd.read_parquet(OUTPUT/f"market{h}.parquet").merge(universe,on=DATE,how="left",validate="1:1")
    d = d.loc[d.session.ge(20)].reset_index(drop=True)
    d["fold"] = half(pd.DatetimeIndex(d[DATE])) - 4039
    cols = sorted(set(sum(features(h).values(),[])))
    if not np.isfinite(d[cols]).all().all() or (h==5 and not d.sched_complete5.all()):
        raise ValueError("Incomplete features")
    return d


def split(d, fold):
    test = d.fold.eq(fold)
    start = d.loc[test,DATE].min()
    train = d.fold.lt(fold) & d.end_date.lt(start)
    if not train.any() or not test.any() or d.loc[train,"end_date"].max() >= start:
        raise ValueError("No safe training period")
    return train, test


def design(train, test, cols):
    tr, te = (frame[cols].to_numpy(dtype=float) for frame in (train,test))
    mean, sd = tr.mean(0), tr.std(0)
    def scale(x):
        v = np.divide(x-mean,sd,out=np.zeros_like(x),where=sd>1e-9).clip(-4,4)
        return np.column_stack([np.ones(len(x)),v])
    return scale(tr), scale(te)


def logit(x, y, v):
    """Intercept with half a positive and half a negative at the training center."""
    penalty = np.full(x.shape[1], .05*len(x))
    penalty[0] = 0
    b = np.zeros(len(penalty))
    b[0] = np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
    for _ in range(60):
        p, p0 = expit(x@b), expit(b[0])
        grad = x.T@(p-y) + penalty*b
        grad[0] += p0-.5
        H = (x.T*(p*(1-p)))@x + np.diag(penalty)
        H[0,0] += p0*(1-p0)
        step = np.linalg.solve(H,grad)
        b -= step/max(1,np.abs(step).max()/2)
        if np.abs(step).max() < 1e-9:
            return expit(v@b)
    raise ValueError("Logistic fit failed")


def ridge(x, y, v, penalty=.5):
    a = np.eye(x.shape[1])*len(x)*penalty
    a[0,0] = 0
    b = np.linalg.solve(x.T@x+a,x.T@y)
    return x@b, v@b


def fit(d, h):
    records, outputs = [], []
    for fold in range(9,14):
        i, j = split(d, fold)
        tr, te = d[i], d[j]
        preds = {}
        for key, cutoff in CUTOFFS.items():
            field = "cross_change" if key=="cross" else "change"
            preds[key+"_event"] = te[field].ge(cutoff).astype(int)
        records.append(dict(horizon=h,fold=fold,train=len(tr),last_label=tr.end_date.max(),
                        first=te[DATE].min(),last=te.end_date.max(),test=len(te),
                        positives=int(tr.change.ge(.15).sum()),large=int(tr.change.ge(.20).sum())))
        for name, cols in features(h).items():
            x, v = design(tr,te,cols)
            fitted, future = ridge(x,tr.actual.to_numpy(),v)
            preds["mean_"+name] = future.clip(-1.,1.)
            for key, cutoff in CUTOFFS.items():
                field = "cross_change" if key=="cross" else "change"
                y = tr[field].ge(cutoff).to_numpy(float)
                preds[key+"_"+name] = logit(x,y,v)
            # Sensitivity for sparse jumps. Estimate the exceedance probability via
            # the distribution of continuous training errors, with half-count smoothing.
            resid = np.sort(tr.actual.to_numpy()-fitted)
            rank = np.searchsorted(resid,te.prior5.to_numpy()+.15-future)
            preds["tail_"+name] = (len(resid)-rank+.5)/(len(resid)+1)
        out = te[META].join(pd.DataFrame(preds,index=te.index))
        if not np.isfinite(out.drop(columns=[DATE,"end_date"])).all().all():
            raise ValueError("Invalid forecast")
        outputs.append(out)
    return pd.concat(outputs,ignore_index=True),records


def run():
    rows = []
    paths = [OUTPUT/f"{s}.parquet" for s in ("calendar","response","news","market1","market5")] + [SEMANTIC,DAILY]
    for h in (1,5):
        p, audit = fit(panel(h),h)
        rows.extend(audit)
        path = OUTPUT/f"alarms{h}.parquet"
        common.atomic_parquet(path,p)
        paths.append(path)
        print(h,len(p),p.jump_event.sum(),p.jump_full.describe().to_dict())
    csv(RESULTS/"fits.csv",rows)
    common.atomic_json(RESULTS/"models.json",{p.as_posix():common.sha256_file(p) for p in paths})


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
