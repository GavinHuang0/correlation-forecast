"""5F. Offline Alpha Vantage sensitivity against the entire 5C route, not just matched queries."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from scripts import news5_coverage as cov, news5_route as route
from scripts.forecast_transfer import common, csv

ROOT=cov.ROOT.parent/"providers/alpha"
LOCAL=cov.LOCAL.parent/"providers/alpha"
DAY=cov.DAY
REQUIRED=["EOG","UNP","GILD","WFC","QCOM"]
PERIODS={"2024H2":("2024-07-01","2024-12-31"),"2026Mar":("2026-03-03","2026-03-06")}
KEY=[DAY,"stock"]
HOUR=pd.Timedelta(hours=1)
REVIEW_HASH="07fd85e6881a3b667c0e11bf4f1513acab8198f71ee07554bc6b9d07448bd5da"


def fingerprint(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def require(files,manifest):
    before=json.loads(manifest.read_bytes())["files"]
    for f in files:
        if common.sha256_file(f)!=before[f.as_posix()]:
            raise ValueError("Archive changed "+str(f))


def cached(files):
    """Reject incomplete tickers. Parent pages at 1000 items cannot stand in for child slices."""
    old=sorted(cov.ALPHA.glob("news_2024_ticker_*.json"))
    manifest=cov.MARCH/"manifest.json"
    require(old+[manifest,cov.NORMAL,cov.RULES,cov.TARGETS,cov.CAL],cov.ROOT/"audit.json")
    files.extend(old+[manifest,cov.NORMAL,cov.RULES,cov.TARGETS,cov.CAL])
    items=[]
    for file in old:
        block=json.loads(file.read_bytes())
        if cov.ov.alpha_response_at_ceiling(block): continue
        items.extend((file.stem.split("_")[-1],x) for x in block["feed"])
    pilot=cov.article_frame(items)
    if set(pilot.symbol)!={"AMD","AVGO","INTC","MU"} or not pilot.utc.dt.year.eq(2024).all():
        raise ValueError("Pilot scope changed")
    mf=json.loads(manifest.read_bytes())
    tasks=defaultdict(list)
    rows=[]
    for response in mf["responses"]:
        file=cov.MARCH/response["path"]
        if common.sha256_file(file)!=response["gzip_sha256"]: raise ValueError("Changed cache")
        payload=cov.ov.load_gzip(file)
        if cov.ov.alpha_response_at_ceiling(payload): continue
        start,stop=[pd.to_datetime(response[k],format="%Y%m%dT%H%M",utc=True) for k in ("time_from","time_to")]
        stop+=pd.Timedelta(minutes=1)
        tasks[response["ticker"]].append((start,stop))
        for x in payload["feed"]:
            if not start<=cov.ov.parse_time(x["time_published"])<stop:
                raise ValueError("Alpha timestamp outside slice")
            rows.append((response["ticker"],x))
    for windows in tasks.values():
        edge=pd.Timestamp("2026-03-01",tz="UTC")
        for left,right in sorted(windows):
            if edge!=left: raise ValueError("Gap or overlap")
            edge=right
        if edge!=pd.Timestamp("2026-03-08",tz="UTC"): raise ValueError("Incomplete ticker")
    if len(tasks)!=22 or len(rows)!=5723: raise ValueError("Wrong sample")
    return {"2024H2":pilot, "2026Mar":cov.article_frame(rows)}


def conservative_clock(utc):
    # Midnight UTC can mean day precision. Defer to the following UTC midnight.
    return utc+pd.to_timedelta(utc.eq(utc.dt.normalize()).astype(int),unit="D")


def close_match(titles,urls,stamps,news):
    """Check all Massive stories visible at each row's deadline. Later issues cannot suppress earlier evidence."""
    if not len(titles): return np.array([],dtype=str)
    start,end=stamps.min()-72*HOUR,stamps.max()
    keys=defaultdict(list)
    urltime={}
    for item in news.sort_values("utc").itertuples():
        urltime.setdefault(item.url,item.utc)
        if item.utc<start or item.utc>=end: continue
        norm=cov.ov.normalize_title(item.title)
        terms=set(norm.split())
        for token in terms:
            keys[token].append((item.utc,norm,terms))
    result=[]
    for title,url,cutoff in zip(titles,urls,stamps):
        if url in urltime and urltime[url]<cutoff:
            result.append("url")
            continue
        norm=cov.ov.normalize_title(title)
        terms=set(norm.split())
        hits=set()
        # Any near match with >=80% Jaccard must contain one term from this prefix.
        for token in sorted(terms,key=lambda w:len(keys.get(w,())))[:len(terms)//5+1]:
            for time,text,other in keys.get(token,()):
                if time>=cutoff: break
                if time<cutoff-72*HOUR: continue
                if norm==text: hits.add("exact")
                elif min(len(terms),len(other))>=6 and cov.similar(terms,other): hits.add("near")
        result.append("exact" if "exact" in hits else "near" if "near" in hits else "distinct")
    return np.array(result)


def detect(candidates,symbols,aliases):
    pieces=[]
    for symbol in symbols:
        names=[cov.has_name(s,symbol,aliases) for s in candidates.model_text]
        sub=candidates[names].copy()
        sub["stock"]=symbol
        sub["headline"]=[cov.has_name(s,symbol,aliases) for s in sub.title]
        pieces.append(sub)
    return pd.concat(pieces,ignore_index=True)


def coverage(frame):
    return dict(stock_days=len(frame),stocks=frame.stock.nunique(),days=frame[DAY].nunique(),
                **{col:int(frame[col].sum()) for col in frame.columns if frame[col].dtype=="bool"})


def build_panel(period,a,massive,baseline,sessions,aliases):
    start,stop=PERIODS[period]
    tickers=sorted(a.symbol.unique())
    b=baseline[baseline.stock.isin(tickers)&baseline[DAY].between(start,stop)].copy()
    if b.duplicated(KEY).any() or b.groupby("stock").size().nunique()!=1:
        raise ValueError("Mismatch on stock dates")
    b=b.assign(base=b.visible.gt(0),period=period)[KEY+["period","base"]]
    grid=b.set_index(KEY)
    if a.groupby("url")[["title","description","utc"]].nunique().gt(1).any().any():
        raise ValueError("Conflicting Alpha records")
    z=a.drop_duplicates("url").copy()
    z["uid"]=z.url.map(fingerprint)
    z["midnight"]=z.utc.dt.normalize().eq(z.utc)
    z["utc"]=conservative_clock(z.utc)
    z=z.sort_values(["utc","uid"]).reset_index(drop=True)
    z["model_text"]=z.title+"\n"+z.description.str[:512]
    z[DAY]=cov.dates_for(z.utc,sessions)
    z["cutoff"]=(z[DAY]+9*HOUR).dt.tz_localize(cov.ZONE).dt.tz_convert("UTC")
    z["early"]=cov.dates_for(z.utc,sessions,minute=15)
    z["late"]=cov.dates_for(z.utc+5*HOUR,sessions)
    z["repeat"]=cov.repeats(z.title,z.utc,z[DAY],6)[:,0]
    z["overlap"]=close_match(z.title,z.url,z.cutoff,massive)
    z["distinct"]=~z.repeat & z.overlap.eq("distinct")
    z["period"]=period
    use=z[z[DAY].between(start,stop)]
    if not use.utc.lt(use.cutoff).all(): raise ValueError("Bad deadline")
    lead=use.publisher.value_counts().index[0]
    summary=dict(period=period,accepted_query_rows=len(a),urls=len(z),active_urls=len(use),
                 duplicate_titles=int(use.repeat.sum()),same_url=int(use.overlap.eq("url").sum()),
                 exact_title=int(use.overlap.eq("exact").sum()),similar_title=int(use.overlap.eq("near").sum()),
                 midnight=int(use.midnight.sum()),sources=use.publisher.nunique(),
                 leader=lead,leader_urls=int(use.publisher.eq(lead).sum()),distinct=int(use.distinct.sum()))
    q=detect(z,tickers,aliases)
    u=q[q.distinct]
    for name,rows,dt in [("alpha",q,DAY),("unique_alpha",u,DAY),("headline",u[u.headline],DAY),
                          ("exclude_leader",u[u.publisher.ne(lead)],DAY),("precise",u[~u.midnight],DAY),
                          ("lag15",u,"early"),("lag5h",u,"late")]:
        # A displaced story must clear a fresh duplicate check at its new deadline.
        if dt!=DAY:
            rows=rows[rows[dt].between(start,stop)].copy()
            edge=(rows[dt]+9*HOUR).dt.tz_localize(cov.ZONE).dt.tz_convert("UTC")
            if dt=="early": edge-=HOUR/4
            rows=rows[close_match(rows.title,rows.url,edge,massive)=="distinct"]
        pair=pd.MultiIndex.from_arrays([rows[dt],rows.stock])
        grid[name]=grid.index.isin(pair)
        grid["extra_"+name]=grid[name]&~grid.base
    grid["union"]=grid.base|grid.unique_alpha
    q=u.merge(grid.reset_index()[KEY+["base"]],on=KEY,how="inner",validate="m:1")
    q["pick"]=[fingerprint("alpha5F:"+x.stock+":"+x.uid) for x in q.itertuples()]
    sample=q[~q.base].sort_values("pick").drop_duplicates(KEY).sort_values(KEY)
    if len(sample)!=grid.extra_unique_alpha.sum(): raise ValueError("Missing sample")
    return grid.reset_index(),summary,z,sample


def attach(sample,alpha,massive):
    """One fixed uniform-by-hash item per added stock-day, nearest strictly earlier report in seven days."""
    left=sample.utc.min()-7*24*HOUR
    right=sample.utc.max()
    mm=massive[massive.utc.between(left,right)].copy()
    mm["uid"]=mm.url.map(fingerprint)
    mm["model_text"]=mm.title+"\n"+mm.description.str[:512]
    mm["provider"]="M"
    all_news=pd.concat([alpha.assign(provider="A"),mm],ignore_index=True).sort_values(["utc","uid"]).reset_index(drop=True)
    vec=HashingVectorizer(ngram_range=(1,2),n_features=2**19,stop_words="english",alternate_sign=False)
    x=vec.transform(all_news.title+" "+all_news.model_text)
    lines=[]
    records=[]
    for row in sample.itertuples():
        i=all_news.index[(all_news.provider=="A")&all_news.uid.eq(row.uid)].item()
        earlier=all_news.index[all_news.utc.ge(row.utc-7*24*HOUR)&all_news.utc.lt(row.utc)]
        best=0
        previous=""
        key=f"{row.period}-{row.stock}-{row.forecast_date:%m%d}"
        lines.append(f"{key} {row.utc} | {row.model_text.replace(chr(10),' | ')}")
        if len(earlier):
            hits=(x[earlier]@x[i].T).toarray().ravel()
            best=hits.max()
            if best>=.15:
                p=all_news.iloc[earlier[hits.argmax()]]
                previous=p.provider+p.uid[:16]
                lines[-1]+=f" | EARLIER {p.utc} {p.model_text.replace(chr(10),' | ')}"
        records.append(dict(key=key,period=row.period,stock=row.stock,date=row.forecast_date,
                            sampled=row.uid[:16],time=row.utc,source=row.publisher,
                            title_hit=row.headline,prior=previous,sim=best,
                            excerpt_hash=fingerprint(row.model_text)))
    return records,[" ".join(v.split()) for v in lines]


def summarize(records,decisions):
    if decisions.key.duplicated().any() or set(records.key)!=set(decisions.key):
        raise ValueError("Review key mismatch")
    if not decisions.code.isin(list("CINURXPH")).all(): raise ValueError("Missing category")
    x=records.merge(decisions,on="key",validate="1:1")
    if (x.prior.eq("")&x.code.isin(["R","U"])).any(): raise ValueError("Missing earlier excerpt")
    rows=[]
    for p,g in x.groupby("period"):
        for group,h in [("all",g),("headline",g[g.title_hit]),("thin",g[g.stock.isin(REQUIRED)])]:
            if not len(h): continue
            rows.append(dict(period=p,group=group,n=len(h),distinct_sampled=h.sampled.nunique(),
                 central=(~h.code.isin(["I","X"])).sum(),substantive=h.code.isin(["N","U","P"]).sum(),
                 operating_or_policy=h.code.isin(["N","U"]).sum(),
                 **{k:h.code.eq(k).sum() for k in "CINURXPH"}))
    return pd.DataFrame(rows)


def main():
    files=[cov.ROOT/"audit.json",route.REPORT/"audit.json"]
    alpha=cached(files)
    source=route.LOCAL/"daily.parquet"
    require([source],route.REPORT/"audit.json")
    files.append(source)
    baseline=pd.read_parquet(source)
    sessions=pd.DatetimeIndex([s.session_date for s in cov.d2.load_sessions(cov.CAL)])
    targets=cov.d2.load_targets(cov.TARGETS)
    aliases=cov.d2.build_aliases(targets,cov.d2.load_static_rules(cov.RULES,targets))
    mass=pd.read_csv(cov.NORMAL,usecols=["title","article_url","description","published_at_utc"],keep_default_na=False)
    mass["utc"]=pd.to_datetime(mass.published_at_utc,utc=True)
    mass=mass[mass.utc<"2026-07-01"].copy()
    mass["url"]=mass.article_url.map(cov.ov.normalize_url)
    frames,totals,articles,packet,bygroup=[],[],[],[],[]
    for period,data in alpha.items():
        panel,stats,items,sample=build_panel(period,data,mass,baseline,sessions,aliases)
        frames.append(panel)
        totals.append(stats)
        report,lines=attach(sample,items,mass)
        articles.extend(report)
        packet.extend(lines)
        for label,subset in [("all",panel),("thin",panel[panel.stock.isin(REQUIRED)]),*list(panel.groupby("stock"))]:
            if len(subset): bygroup.append(dict(period=period,group=label,**coverage(subset)))
    reviewed="\n".join(packet)+"\n"
    if fingerprint(reviewed)!=REVIEW_HASH: raise ValueError("Re-review changed context before scoring")
    common.atomic_text(LOCAL/"packet.txt",reviewed)
    files.append(LOCAL/"packet.txt")
    files.extend([ROOT/"decisions.csv",ROOT/"access.json"])
    labels=summarize(pd.DataFrame(articles),pd.read_csv(ROOT/"decisions.csv"))
    report_files=dict(panel=pd.concat(frames),sources=totals,review=articles,coverage=bygroup,relevance=labels)
    for name,d in report_files.items():
        path=ROOT/(name+".csv")
        csv(path,d)
        files.append(path)
    common.atomic_json(ROOT/"audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in files+[Path(__file__).relative_to(Path.cwd())]},
                       historical_receipt_verified=False,versions_verified=False))
    print(pd.DataFrame(totals).to_string(index=False))
    print(pd.DataFrame(bygroup).query("group in ['all','thin']").to_string(index=False))
    print(labels.to_string(index=False))


if __name__=="__main__":
    main()
