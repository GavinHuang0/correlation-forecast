"""Independent audit of overnight correction and forecast blending experiments.

Use only original exchange bars, reference archives, scores and saved outputs.
No shock-model or scoring functions are imported.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRICES = Path("data/prices/alpaca")
ARCHIVE = Path("outputs/forecast_transfer")
OUT = ARCHIVE / "shocks"
REPORT = Path("experiments/forecast_transfer/shocks")
AUDIT = REPORT / "audit"
START = pd.Timestamp("2024-07-01")
END = pd.Timestamp("2026-06-30")
DATE = "forecast_date"
META = ["fold",DATE,"sector","stock","target","end_date","actual_fisher_z",
        "actual_correlation","extended","event","post","jump","session"]
DIGESTS = {}


def checked(path):
    DIGESTS[path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def require(cond, label):
    if not cond:
        raise ValueError(label)


def compare(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, rtol=0., atol=tol, equal_nan=False)


def intraday():
    cal = checked(PRICES/"calendar/2016-01-01_2026-06-30.json")
    rows = json.loads(cal.read_bytes())["sessions"]
    windows = [pd.date_range(r["date"]+" "+r["open"], r["date"]+" "+r["close"],
                             freq="15min", inclusive="left", tz="America/New_York")
               for r in rows if "2024" <= r["date"] <= "2026-06-30"]
    dates = pd.DatetimeIndex([w[0].date() for w in windows])
    stamps = windows[0].append(windows[1:]).tz_convert("UTC")
    offsets = np.r_[0, np.cumsum([len(w) for w in windows])]
    groups = json.loads(checked(Path("config/price_universe.json")).read_bytes())["sectors"]
    stocks = pd.Index([n for g in groups for n in g["stocks"]])
    funds = [g["benchmark"] for g in groups]
    sectors = {n:g["name"] for g in groups for n in g["stocks"]}
    require(stocks.is_unique and len(stocks)==30 and len(funds)==5,"Universe changed")
    returns,closes = [],[]
    for name in [*stocks,*funds,"SPY"]:
        paths = [PRICES/f"15min/sip/all/{name}/{year}.csv.gz" for year in (2024,2025,"2026-01-01_2026-06-30")]
        p = pd.concat([pd.read_csv(checked(f), usecols=["timestamp_utc","open","close","symbol"])
                       for f in paths], ignore_index=True)
        require(p.symbol.eq(name).all(),name)
        np.testing.assert_array_equal(pd.to_datetime(p.timestamp_utc,utc=True),stamps)
        prior = p.close.shift().to_numpy(copy=True)
        prior[offsets[:-1]] = p.open.to_numpy()[offsets[:-1]]
        returns.append(np.log(p.close.to_numpy()/prior))
        closes.append(p.close.to_numpy()[offsets[1:]-1])
    block = np.column_stack(returns)
    require(np.isfinite(block).all(),"Regular grid incomplete")
    daily = np.add.reduceat(block**2,offsets[:-1],axis=0)
    scale = np.sqrt(pd.DataFrame(daily).rolling(21).mean().to_numpy())
    overnight(dates,stocks.append(pd.Index([*funds,"SPY"])),np.column_stack(closes),scale)
    stock = block[:,:30]
    simple = np.expm1(stock)
    sums = np.repeat(simple.reshape(-1,5,6).sum(axis=2),6,axis=1)
    peer = np.log1p((sums-simple)/5)
    benchmarks = {"loo":peer, "etf":np.repeat(block[:,30:35],6,axis=1)}
    return dates, offsets, stocks, sectors, stock, benchmarks


def overnight(dates,names,closes,scale):
    """Recompute the 08:45 gaps using only raw UTC timestamps as bar selectors."""
    files = Path("data/prices/alpaca-extended/15min/sip/all/premarket")
    first = dates.searchsorted(START)
    gaps,exact = [],[]
    for pos in range(first,len(dates)):
        day = dates[pos]
        path = files/f"{day.year}/{day.date()}.csv.gz"
        pm = pd.read_csv(checked(path),usecols=["timestamp_utc","symbol","close"])
        local = pd.to_datetime(pm.timestamp_utc,utc=True).dt.tz_convert("America/New_York")
        minute = local.dt.hour*60+local.dt.minute
        require(local.dt.date.eq(day.date()).all() and minute.mod(15).eq(0).all(),"Unexpected PM date")
        valid = pm.loc[minute.between(240,510)].sort_values("timestamp_utc")
        last = valid.drop_duplicates("symbol",keep="last").set_index("symbol").close.reindex(names)
        gaps.append(np.log(last.to_numpy()/closes[pos-1])/scale[pos-1])
        mark = pm.loc[minute==510].set_index("symbol").close.reindex(names)
        exact.append(np.log(mark.to_numpy()/closes[pos-1])/scale[pos-1])
    base = OUT/"features"
    calendar = pd.read_csv(checked(REPORT/"features/calendar.csv"),parse_dates=[DATE,"asof_session"])
    calendar = calendar.loc[calendar[DATE]>=START]
    np.testing.assert_array_equal(calendar[DATE],dates[first:])
    np.testing.assert_array_equal(calendar.asof_session,dates[first-1:-1])
    for tag,expected in (("",np.array(gaps)),("fresh",np.array(exact))):
        market = pd.read_parquet(checked(base/f"{tag}market.parquet")).set_index(DATE)
        stocks = pd.read_parquet(checked(base/f"{tag}stocks.parquet"))
        compare(market.loc[dates[first:],"m_gap"],expected[:,-1])
        for col,values in (("x_raw",expected[:,:30]),("s_gap",np.repeat(expected[:,30:35].clip(-5,5),6,1))):
            saved = stocks.pivot(index=DATE,columns="stock",values=col).loc[dates[first:],names[:30]]
            np.testing.assert_allclose(saved,values,atol=1e-10,rtol=0.,equal_nan=True)


def pairs(x):
    z = x/np.linalg.norm(x,axis=0)
    a = z.T@z
    return a[np.triu_indices(30,1)].mean()


def reconstruct():
    dates,off,stocks,sectors,stock,bench = intraday()
    halves = dates.year*2+(dates.month>6).astype(int)
    for h in (1,5):
        ix = np.arange(dates.searchsorted(START),len(dates)+1-h)
        ix = ix[halves[ix]==halves[ix+h-1]]
        orig = dates[ix]
        market = pd.read_parquet(checked(ARCHIVE/f"jumps/market{h}.parquet"))
        market = market.loc[market[DATE]>=START].reset_index(drop=True)
        np.testing.assert_array_equal(market[DATE],orig)
        np.testing.assert_array_equal(market.end_date,dates[ix+h-1])
        moments = {k:[] for k in bench}
        future,past = [],[]
        for p in ix:
            w = slice(off[p],off[p+h])
            x = stock[w]
            future.append(pairs(x))
            past.append(pairs(stock[off[p-5]:off[p]]))
            for k,r in bench.items():
                y = r[w]
                moments[k].append(np.sum(x*y,axis=0)/np.sqrt(np.sum(x*x,axis=0)*np.sum(y*y,axis=0)))
        compare(market.actual,future)
        compare(market.prior5,past)
        jump = np.subtract(future,past)>=.15
        require((len(ix),jump.sum())==({1:(501,40),5:(485,23)})[h],"Unexpected jump support")
        for kind in bench:
            target = ("t1_" if h==1 else "t2_")+kind
            source = pd.read_parquet(checked(ARCHIVE/f"extension/final/{target}.parquet"))
            require(source.target.eq(target).all() and not source.duplicated([DATE,"stock"]).any(),target)
            np.testing.assert_array_equal(source[DATE],orig.repeat(30))
            np.testing.assert_array_equal(source.end_date,dates[ix+h-1].repeat(30))
            np.testing.assert_array_equal(source.sector,source.stock.map(sectors))
            np.testing.assert_array_equal(source.jump,np.repeat(jump,30))
            codes = stocks.get_indexer(source.stock)
            require(codes.min()>=0,"Unexpected symbol")
            rho = np.array(moments[kind])[np.arange(len(ix)).repeat(30),codes]
            compare(source.actual_correlation,rho)
            compare(source.actual_fisher_z,np.arctanh(rho))
            old = pd.read_parquet(checked(ARCHIVE/f"adaptation/final/{target}.parquet"))
            pd.testing.assert_frame_equal(source[META],old[META],check_exact=True)
            incumbent = source.control_fixed if h==1 else source.control_native
            compare(incumbent,old.tuned)
            require(source.extended.sum()==(1569 if h==1 else 2803),"Protection count")
            yield target,h,source,incumbent,dict(rows=len(source),dates=len(ix),jumps=int(jump.sum()),
                    protected=int(source.extended.sum()),max_label_diff=float(np.max(abs(source.actual_correlation-rho))),
                    max_market_diff=float(np.max(abs(market.actual-future))))


def warnings(h):
    """Recompute all evaluation alert cutoffs and ranks from previously issued predictions."""
    folder = OUT/"detection"
    full = pd.read_parquet(checked(folder/f"full{h}.parquet"))
    scores = pd.read_parquet(checked(folder/f"h{h}.parquet"))
    labels = pd.read_parquet(checked(folder/f"labels{h}.parquet"))
    market = pd.read_parquet(ARCHIVE/f"jumps/market{h}.parquet")
    market = market.loc[market[DATE]>="2024-01-01"].reset_index(drop=True)
    np.testing.assert_array_equal(full[DATE],market[DATE])
    test = market[DATE]>=START
    pd.testing.assert_frame_equal(full.loc[test].reset_index(drop=True),scores,check_exact=True)
    np.testing.assert_array_equal(labels[DATE],scores[DATE])
    np.testing.assert_array_equal(labels.end_date,market.loc[test,"end_date"])
    compare(labels.actual,market.loc[test,"actual"])
    compare(labels.prior5,market.loc[test,"prior5"])
    np.testing.assert_array_equal(labels.event,market.loc[test,"change"].ge(.15))
    compare(full.p,.5*(full.p_lag+full.p_night))
    compare(full.p_lag,.5*(full.p_long_logit+full.p_long_tail))
    compare(full.p_night,.5*(full.p_night_logit+full.p_night_tail))
    online = pd.read_parquet(checked(folder/f"online{h}.parquet"))
    np.testing.assert_array_equal(online[DATE],full[DATE])
    active = online.prior_count.gt(0)
    require((online.loc[active,"last_oos"]<online.loc[active,DATE]).all(),"Online update cutoff")
    compare(online.original,full.p)
    gap = pd.read_parquet(OUT/"features/market.parquet").set_index(DATE).m_abs
    metrics = pd.read_csv(checked(REPORT/"detection/metrics.csv"))
    metrics = metrics.loc[metrics.horizon.eq(h)].set_index("model")
    def auc(z):
        pos = z[labels.event].to_numpy()[:,None]
        neg = z[~labels.event].to_numpy()[None,:]
        return ((pos>neg)+.5*(pos==neg)).mean()
    for name in [c for c in full if c=="rank" or c.startswith("rank_")]:
        suffix = name[4:]
        x = full[DATE].map(gap) if suffix=="_abs" else full["p"+suffix]
        require(np.isfinite(x).all(),name)
        if suffix!="_abs":
            require(x.between(0,1).all(),name)
        prior = pd.concat([x.shift(k) for k in range(1,64)],axis=1)[test]
        cutoff = prior.quantile(.90,axis=1)
        np.testing.assert_array_equal(x[test]>cutoff,scores["alert"+suffix])
        rank = (prior.lt(x[test],axis=0).sum(axis=1)+.5*prior.eq(x[test],axis=0).sum(axis=1))/63
        compare(rank,scores[name])
        row = metrics.loc[suffix.lstrip("_") or "primary"]
        alert = scores["alert"+suffix]
        compare(auc(scores[name]),row.rank_auc)
        compare([row.alarms,row.hits,row.false_alarms],
                [alert.sum(),(alert&labels.event).sum(),(alert&~labels.event).sum()])
        if suffix!="_abs":
            p = scores["p"+suffix]
            compare([p.mean(),np.mean((p-labels.event)**2),auc(p)],[row.predicted,row.brier,row.auc])
    return scores.set_index(DATE)


def schedule():
    rows = {}
    for name,prior,origin in [("reference","last_train_label","first_forecast"),
                              ("detection","last","test_start"),("adjust","last_label","first_test")]:
        path = REPORT/name/"fits.csv"
        f = pd.read_csv(checked(path),parse_dates=[prior,origin])
        require(len(f)>0 and f[prior].lt(f[origin]).all(),f"Training overlaps {name} forecast")
        require(f[origin].max()<=END,"Sealed data")
        if name=="detection":
            require(set(f.fold)==set(range(9,14)),"Incomplete morning fits")
        else:
            for t,g in f.groupby("target"):
                data = pd.read_parquet(checked(OUT/f"reference/{t}.parquet"))
                first = data.groupby("fold")[DATE].min()
                np.testing.assert_array_equal(g.fold.map(first),g[origin])
                if name=="adjust":
                    for fit in g.itertuples():
                        train = data.loc[(data[DATE]<fit.first_test)&(~data.extended)]
                        test = data.loc[data.fold==fit.fold]
                        require(train.end_date.max()==fit.last_label,"Wrong last training date")
                        compare([len(train),len(test),test.extended.sum()],
                                [fit.train_rows,fit.test_rows,fit.protected])
        rows[name] = len(f)
    return rows


def recalculate(panel,rows):
    """Recompute pooled and half-year point estimates without resampling."""
    require(len(rows)>0,"Missing paired rows")
    for (scope,scale),table in rows.groupby(["scope","scale"]):
        mask = {"all":panel.stock.notna(),"other4":panel.sector.ne("Semiconductors"),
                "semi":panel.sector.eq("Semiconductors")}[scope]
        p = panel.loc[mask]
        require(table.rows.eq(len(p)).all() and table.dates.eq(p[DATE].nunique()).all(),scope)
        names = list(set(table.model)|set(table.reference))
        require(scale in ("rho","z"),scale)
        actual = p.actual_correlation if scale=="rho" else p.actual_fisher_z
        preds = np.tanh(p[names]) if scale=="rho" else p[names]
        losses = preds.sub(actual,axis=0).pow(2)
        per_half = losses.groupby(p.fold).mean()
        for name,loss in [("gain",losses.mean()),*per_half.iterrows()]:
            ratios = loss.loc[table.model].to_numpy()/loss.loc[table.reference].to_numpy()
            compare(100*(1-ratios),table[name],tol=1e-8)
    return len(rows)


def validate_keys(panel,source,control,models):
    pd.testing.assert_frame_equal(panel[META],source[META],check_exact=True)
    compare(panel.incumbent,control)
    require(np.isfinite(panel[models].to_numpy()).all(),"Nonfinite candidate")
    protected = panel.extended
    for key in models:
        np.testing.assert_array_equal(panel.loc[protected,key],control[protected])


def adjust_checks(p,h):
    compare(p.combined,.5*(p.incumbent+p.unshrunk))
    compare(p.combined,p.market+p.local-p.incumbent)
    compare(p.local,p.sector_only+p.stock_only-p.incumbent)
    compare(p.path_local,p.path+2*(p.local-p.incumbent))
    unprotected = p.loc[~p.extended]
    for key,cols in [("sector_only",[DATE]),("stock_only",[DATE,"sector"])]:
        diff = unprotected[key]-unprotected.incumbent
        means = diff.groupby([unprotected[c] for c in cols]).mean()
        compare(means,0.)
    if h==5:
        compare(p.early_block,p.incumbent)
    else:
        compare(p.without_early,p.incumbent)


def blend_checks(p,h,source,signals,models):
    semi = p.sector.eq("Semiconductors")
    weights = pd.read_csv(checked(REPORT/f"blend/h{h}_weights.csv"),parse_dates=[DATE]).set_index(DATE)
    np.testing.assert_array_equal(weights.index,signals.index)
    gap = pd.read_parquet(OUT/"features/market.parquet").set_index(DATE).m_gap.loc[signals.index]
    rules = {"static":.075,"quarter":.25,"half":.5,"full":1.,"switch":.5*signals.alert,
             "down":.5*np.clip(-gap-.5,0.,1.)}
    for key in ("dynamic","lag","recent","simple","night","gap","abs","old_pre","old_price"):
        values = signals["rank" if key=="dynamic" else "rank_"+key]
        rules[key] = np.clip((values-.70)/.60,0.,.5)
    challengers = {"long":source.hold_fixed if h==1 else source.hold_wide}
    if h==5:
        challengers["short"] = source.control_wide
    for key,weight in rules.items():
        compare(weights[key],weight)
        w = p[DATE].map(weight) if isinstance(weight,pd.Series) else weight
        for age,challenger in challengers.items():
            expected = (1-w)*p.incumbent+w*challenger
            compare(p[key+"_"+age],expected.where(~semi,p.incumbent))
    adj = pd.read_parquet(OUT/f"adjust/{source.target.iat[0]}.parquet")
    compare(p.adjust_only,adj.combined.where(~semi,p.incumbent))
    compare(p.joint_long,p.dynamic_long+p.adjust_only-p.incumbent)
    compare(p.joint_half,p.half_long+p.adjust_only-p.incumbent)
    compare(p.joint_quarter,p.quarter_long+p.adjust_only-p.incumbent)
    compare(p.tilt,p.quarter_long+.5*(p.dynamic_long-p.incumbent))
    for key in models:
        np.testing.assert_array_equal(p.loc[semi,key],p.loc[semi,"incumbent"])


def check_controls(p,h,t,signals):
    """Verify allocation checks separately from primary blends."""
    a = pd.read_parquet(checked(OUT/f"adjust/{t}.parquet"))
    b = pd.read_parquet(checked(OUT/f"blend/{t}.parquet"))
    compare(p.overnight,a.combined)
    compare(p.last_gap,a.last_gap)
    compare(p.dynamic_long,b.dynamic_long)
    compare(p.lag_long,b.lag_long)
    compare(p.both,p.overnight+b.dynamic_long-p.incumbent)
    compare(p.fixed25,p.overnight+b.quarter_long-p.incumbent)
    compare(p.fixed50,p.overnight+b.half_long-p.incumbent)
    compare(p.prior_only,p.overnight+b.lag_long-p.incumbent)
    history = pd.read_parquet(checked(OUT/f"detection/full{h}.parquet")).set_index(DATE)
    w = np.clip((history["rank"]-.7)/.6,0,.5)
    ix = w.index.get_indexer(signals.index)
    require(ix.min()>=42,"Incomplete assignment history")
    changes = b.full_long-b.incumbent
    for name,weight in {"lagged_mean":[w.iloc[k-42:k].mean() for k in ix],
                        "stale":w.iloc[ix-20].values,"tenth":.1,
                        "equal_ex_post":w.iloc[ix].mean()}.items():
        z = pd.Series(weight,index=signals.index)
        compare(p[name],p.incumbent+p[DATE].map(z)*changes)


def main():
    fits = schedule()
    signals = {h:warnings(h) for h in (1,5)}
    results = {}
    tables = {name:pd.read_csv(checked(REPORT/name/"scores.csv")) for name in ("adjust","blend","checks")}
    for t,h,source,control,meta in reconstruct():
        for name,table in tables.items():
            panel = pd.read_parquet(checked(OUT/name/f"{t}.parquet"))
            rows = table.loc[table.target==t]
            models = sorted(set(panel.columns)-set(META))
            validate_keys(panel,source,control,models)
            if name=="adjust":
                adjust_checks(panel,h)
            elif name=="blend":
                blend_checks(panel,h,source,signals[h],models)
            else:
                check_controls(panel,h,t,signals[h])
            meta[name] = dict(models=len(models),paired_rows=recalculate(panel,rows))
        results[t] = meta
        print(t, meta)
    for name,table in tables.items():
        require(sum(meta[name]["paired_rows"] for meta in results.values())==len(table),"Unchecked comparisons")
    report = dict(tests=results,fit_rows=fits,digests=DIGESTS)
    AUDIT.mkdir(parents=True,exist_ok=True)
    (AUDIT/"verification.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("Verified",sum(map(len,tables.values())),"paired rows and",len(DIGESTS),"files.")


if __name__=="__main__":
    main()
