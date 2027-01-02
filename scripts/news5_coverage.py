"""5A. Reconcile the two news caches to the frozen stock-date keys. No downloads or inference."""
from collections import Counter, defaultdict, deque
from pathlib import Path
import json

import numpy as np
import pandas as pd

from scripts import (build_v2_deterministic_news_features as d2, compare_news_provider_overlap as ov,
                     forecast_news_audit as old, selection_benchmark as bench)
from scripts.quant_deterministic_news_training_v4 import common

ROOT=Path("experiments/forecast_transfer/news/coverage")
LOCAL=Path("outputs/forecast_transfer/news/coverage")
MASSIVE=Path("data/raw/massive/ordinary_news")
ALPHA=Path("data/raw/alpha_vantage_news")
MARCH=ALPHA/"postcutoff_overlap_v1"
NORMAL=Path("data/features/news_deterministic/massive_v1/normalized_articles.csv.gz")
CAL=Path("data/prices/alpaca/calendar/2016-01-01_2026-06-30.json")
RULES=Path("config/news_deterministic_v2_static_rules.json")
TARGETS=Path("config/news_target_universe_30.json")
DAY="forecast_date"
KEY=[DAY,"sector","stock"]
ZONE="America/New_York"


def write(name,frame):
    common.atomic_text(ROOT/(name+".csv"),frame.to_csv(index=False,float_format="%.7f",lineterminator="\n"))


def dates_for(publication,dates,minute=0):
    """Return first session strictly past the publication time. minute=30 means 08:30."""
    sessions=pd.DatetimeIndex(dates)
    if sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise ValueError("Wrong calendar")
    cutoff=(sessions+pd.Timedelta(hours=9,minutes=-minute)).tz_localize(ZONE).tz_convert("UTC")
    idx=cutoff.searchsorted(pd.DatetimeIndex(publication),side="right")
    return sessions.append(pd.DatetimeIndex([pd.NaT])).take(idx)


def period(dates):
    return dates.dt.strftime("%Y")+np.where(dates.dt.month<=6,"H1","H2")


def massive(files):
    """Validate every page hash, query coverage, row count and normalized identity."""
    fields=["provider_article_id","published_at_utc","query_tickers","query_copy_count",
            "title","description","article_url","publisher_name"]
    norm=pd.read_csv(NORMAL,usecols=fields,keep_default_na=False).rename(columns={
        "provider_article_id":"article_id","publisher_name":"publisher"})
    if norm.article_id.duplicated().any(): raise ValueError("Duplicate normalized ID")
    files.append(NORMAL)
    copies=Counter()
    queries=defaultdict(set)
    texts={}
    for group in ["free_v1","free_v1_benchmarks"]:
        base=MASSIVE/group
        files.append(base/"manifest.json")
        mf=json.loads(files[-1].read_bytes())
        if mf["status"]!="complete" or set(mf["completed_tickers"])!=set(mf["scope"]["tickers"]):
            raise ValueError("Massive query incomplete")
        if {base/row["path"] for row in mf["pages"]}!=set(base.glob("pages/*/*.json.gz")):
            raise ValueError("Massive page list mismatch")
        seen=0
        for row in mf["pages"]:
            file=base/row["path"]
            if common.sha256_file(file)!=row["gzip_sha256"]: raise ValueError("Changed Massive page")
            batch=ov.load_gzip(file)["results"]
            if len(batch)!=row["result_count"]: raise ValueError("Missing page rows")
            seen+=len(batch)
            for x in batch:
                k=x["id"]
                copies[k]+=1
                queries[k].add(row["ticker"])
                vals=(x["title"].strip(),(x.get("description") or "").strip(),
                      ov.parse_time(x["published_utc"]).replace(microsecond=0))
                if texts.setdefault(k,vals)!=vals: raise ValueError("Inconsistent raw payload")
        if seen!=mf["totals"]["results"]: raise ValueError("Wrong query count")
    if set(norm.article_id)!=set(copies): raise ValueError("Missing normalized ID")
    norm["utc"]=pd.to_datetime(norm.published_at_utc,utc=True)
    for x in norm.itertuples():
        if (copies[x.article_id]!=x.query_copy_count or queries[x.article_id]!=set(x.query_tickers.split(";"))
                or texts[x.article_id]!=(x.title,x.description,x.utc)):
            raise ValueError("Raw records disagree with normalized archive")
    # The end of the forecast study is the final eligible morning. Later material is out of scope.
    sessions=pd.DatetimeIndex([s.session_date for s in d2.load_sessions(CAL)])
    norm[DAY]=dates_for(norm.utc,sessions)
    norm["period"]=period(norm[DAY])
    norm["exact_cutoff"]=norm.utc.dt.tz_convert(ZONE).dt.strftime("%H:%M:%S").eq("09:00:00")
    return norm,sessions


def has_name(text,symbol,aliases):
    return d2.ticker_text_present(text,symbol) or any(d2.literal_present(text,a) for a in aliases[symbol])


def scoped(norm,sessions,files):
    rows,articles=old.read_corpus()
    files.extend([old.ARTICLES,old.SOURCE,old.SELECTED,old.SOURCE.parent/"stock_day_scope.parquet"])
    scope=pd.read_parquet(files[-1],columns=KEY+["expected_assignment_count"])
    scope[DAY]=pd.to_datetime(scope[DAY])
    if not np.array_equal(scope[DAY].sort_values().unique(),sessions[sessions>="2022-11-01"]):
        raise ValueError("Missing coverage dates")
    x=norm.loc[norm[DAY].isin(scope[DAY])].copy()
    q=x.merge(articles.drop(columns="published_at_utc"),on=[DAY,"article_id"],how="left",validate="1:1")
    q["routed"]=q.age_hours.notna()
    if q.routed.sum()!=len(articles): raise ValueError("Not all articles assigned to first eligible cutoff")
    q["selected"]=q.selected.eq(True)
    active=q.loc[q.routed].copy()
    active["full"]=active.title.where(active.description.eq(""),active.title+"\n\n"+active.description)
    if not active.source_description_char_count.eq(active.description.str.len()).all():
        raise ValueError("Description lengths disagree")
    active["age_minutes"]=60*active.age_hours
    active["cut"]=active.description_was_bounded.eq(True)
    if not active.full.ne(active.model_text).equals(active.cut): raise ValueError("Different model view")
    firms=set(scope.stock.unique())
    q["query_fund_only"]=~q.query_tickers.str.split(";").map(lambda tags:bool(set(tags)&firms))
    raw_counts=rows.groupby(KEY).size().rename("rows")
    panel=scope.join(raw_counts,on=KEY)
    if not panel.rows.fillna(0).eq(scope.expected_assignment_count).all(): raise ValueError("Missing rows")
    # Priors from the legacy parser are checked again against the actual text. Restrict to routed direct hits.
    targets=d2.load_targets(TARGETS)
    aliases=d2.build_aliases(targets,d2.load_static_rules(RULES,targets))
    info=active.set_index("article_id")
    direct=rows[rows.direct].copy()
    direct["full_match"]=direct.visible
    misses=direct[~direct.visible & direct.article_id.map(info.cut)]
    full_text=info.full.to_dict()
    direct.loc[misses.index,"full_match"]=[has_name(full_text[x.article_id],x.stock,aliases) for x in misses.itertuples()]
    heads=info.title.to_dict()
    direct["head_match"]=[has_name(heads[x.article_id],x.stock,aliases) for x in direct.itertuples()]
    if (direct.head_match&~direct.visible).any(): raise ValueError("Unexpected headline-only matches")
    direct["I"]=direct.role.eq("I")
    direct["hidden_I"]=direct.I&~direct.visible
    direct["recovered_I"]=direct.hidden_I&direct.full_match
    direct["common_visible"]=direct.visible&direct.role.eq("C")
    direct["visible_I"]=direct.I&direct.visible
    direct["mentions_early"]=direct.visible&direct.age_hours.gt(.5)
    direct["clip_recovered"]=direct.full_match&~direct.visible
    direct["metadata_only"]=~direct.full_match
    direct["visible_uncapped"]=direct.visible
    direct["direct_uncapped"]=True
    for name in ["direct","visible","full_match","head_match","I","hidden_I","recovered_I","common_visible",
                 "visible_I","mentions_early","clip_recovered","metadata_only"]:
        direct[name]=direct[name]&direct.selected
    fields=["direct","direct_uncapped","visible","visible_uncapped","full_match","head_match","I","hidden_I",
            "recovered_I","common_visible","visible_I","mentions_early","clip_recovered","metadata_only"]
    totals=direct.groupby(KEY)[fields].sum()
    count=rows[rows.selected].groupby(KEY).size().rename("selected")
    panel=panel[KEY].join(totals,on=KEY).join(count,on=KEY).fillna(0)
    panel[fields+["selected"]]=panel[fields+["selected"]].astype(int)
    for mins in (15,30,60):
        temp=direct[direct.visible].copy()
        temp[DAY]=dates_for(temp.article_id.map(info.utc),sessions,mins)
        n=temp.groupby(KEY).size().rename("lag"+str(mins))
        panel=panel.join(n,on=KEY)
        panel[n.name]=panel[n.name].fillna(0).astype(int)
    panel["period"]=period(panel[DAY])
    return q,active[active.selected].copy(),panel.sort_values(KEY),aliases


def zero_run(values):
    peak=run=0
    for n in values:
        run=0 if n else run+1
        peak=max(peak,run)
    return peak


def coverage(p):
    result=dict(rows=len(p),stocks=p.stock.nunique(),dates=p[DAY].nunique())
    for c in ["selected","direct","direct_uncapped","visible","visible_uncapped","I","full_match",
              "head_match","visible_I","mentions_early","common_visible","lag15","lag30","lag60"]:
        result[c+"_days"]=int(p[c].gt(0).sum())
        result[c+"_share"]=result[c+"_days"]/len(p)
    for c in ["direct","visible","I","hidden_I","recovered_I","clip_recovered","metadata_only",
              "common_visible","visible_I"]:
        result[c+"_assignments"]=int(p[c].sum())
    result["max_run_no_visible"]=max(zero_run(x.visible) for _,x in p.groupby("stock"))
    result["days_lost_to_cap"]=int((p.visible_uncapped.gt(0)&p.visible.eq(0)).sum())
    result["days_visible_only_common"]=int((p.visible.gt(0)&p.visible_I.eq(0)).sum())
    result["days_lost_to_clip"]=int((p.full_match.gt(0)&p.visible.eq(0)).sum())
    result["days_lost_lag30"]=int((p.visible.gt(0)&p.lag30.eq(0)).sum())
    result["days_added_lag30"]=int((p.visible.eq(0)&p.lag30.gt(0)).sum())
    return result


def align(panel,files):
    out,parts=[],[]
    for target in bench.CHOICES:
        ref=bench.load(target)
        files.append(bench.DATA/f"{target}.csv")
        use=ref[KEY+["protected"]].merge(panel,on=KEY,how="left",validate="1:1")
        if use.isna().any().any(): raise ValueError("Missing benchmark rows")
        for subset,d in [("all",use),("protected",use[use.protected]),("other",use[~use.protected])]:
            out.append(dict(target=target,subset=subset,**coverage(d)))
        if target.endswith("etf"):
            for group in ["stock","sector","period"]:
                for name,d in use.groupby(group):
                    parts.append(dict(horizon=target[:2],group=group,part=name,**coverage(d)))
    write("alignment",pd.DataFrame(out))
    write("groups",pd.DataFrame(parts))
    common.atomic_parquet(LOCAL/"availability.parquet",panel)


def similar(a,b,threshold=.8):
    """Jaccard threshold on sets of normalized terms."""
    if not a or not b or min(len(a),len(b))<threshold*max(len(a),len(b)):
        return False
    overlap=len(a&b)
    return overlap>=threshold*(len(a)+len(b)-overlap)


def repeats(texts,utc,dates,minimum):
    """Count each later document once if any previous qualifying match in 72h."""
    active=deque()
    index=defaultdict(set)
    exact=defaultdict(set)
    result=[]
    for j,(text,stamp,date) in enumerate(zip(texts,utc,dates)):
        while active and stamp-active[0][1]>pd.Timedelta(hours=72):
            i,_,prev,terms,_=active.popleft()
            exact[prev].remove(i)
            if not exact[prev]: del exact[prev]
            for word in terms:
                index[word].remove(i)
                if not index[word]: del index[word]
        norm=ov.normalize_title(text)
        terms=set(norm.split())
        candidates=set(exact.get(norm,()))
        if len(terms)>=minimum:
            # At most len(A)*(1-threshold) missing terms. One prefix term must match.
            prefix=sorted(terms,key=lambda word:len(index.get(word,())))[:len(terms)//5+1]
            for word in prefix: candidates.update(index.get(word,()))
        hits=[]
        if candidates:
            for i,_,prev,prior,d in active:
                if i in candidates and (prev==norm or (min(len(terms),len(prior))>=minimum and similar(terms,prior))):
                    hits.append((prev==norm,d==date))
        result.append([bool(hits),any(a for a,_ in hits),any(b for _,b in hits)])
        active.append((j,stamp,norm,terms,date))
        exact[norm].add(j)
        for word in terms: index[word].add(j)
    return np.asarray(result)


def archive_summary(norm,q,a,panel,sessions):
    raw=norm[norm[DAY].notna()].copy()
    years=[]
    for year in range(2016,2027):
        r=raw[raw[DAY].dt.year==year]
        n=((sessions.year==year)&(sessions>="2016-06-22")).sum()
        years.append(dict(year=year,sessions=n,occupied=r[DAY].nunique(),articles=len(r),
                          raw_query_copies=int(r.query_copy_count.sum()),publishers=r.publisher.nunique(),
                          first=r[DAY].min(),last=r[DAY].max()))
    write("archive",pd.DataFrame(years))
    a=a.sort_values(["utc","article_id"]).reset_index(drop=True)
    for key,field,k in [("title","title",6),("excerpt","model_text",20)]:
        a[[key+"_match",key+"_exact",key+"_same_day"]]=repeats(a[field],a.utc,a[DAY],k)
    # Canonical URL agreement can reflect reused pages. Report independently.
    a["url"]=a.article_url.map(ov.normalize_url)
    a["repeated_url"]=a.url.ne("")&a.duplicated("url")
    a["midnight_utc"]=a.utc.dt.strftime("%H%M%S").eq("000000")
    a["exact_session_cutoff"]=a.exact_cutoff&a.utc.dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize().isin(sessions)
    keep=[DAY,"article_id","publisher","age_minutes","cut","midnight_utc","exact_session_cutoff","repeated_url",
          *[tag+"_"+x for tag in ("title","excerpt") for x in ("exact","match","same_day")]]
    common.atomic_parquet(LOCAL/"selected_checks.parquet",a[keep])
    records=[]
    cohorts=[(name,p[DAY].unique()) for name,p in panel.groupby("period")]
    cohorts.extend([("v1",panel.loc[panel[DAY]>="2024-07-01",DAY].unique()),("all",panel[DAY].unique())])
    for name,days in cohorts:
        g=q[q[DAY].isin(days)]
        x=a[a[DAY].isin(days)]
        shares=x.publisher.value_counts(normalize=True)
        t=panel[panel[DAY].isin(days)]
        records.append(dict(period=name,sessions=len(days),raw_ids=len(g),copies=g.query_copy_count.sum(),
             fund_only=g.query_fund_only.sum(),routed=int(g.routed.sum()),selected=len(x),
             no_selected_days=len(days)-x[DAY].nunique(),selected_daily=len(x)/len(days),
             leading_publisher=shares.index[0],leading_share=shares.iat[0],hhi=shares.pow(2).sum(),
             raw_description_median=x.source_description_char_count.median(),
             model_chars_median=x.model_text.str.len().median(),headline_only=x.description.eq("").sum(),
             clipped=x.cut.sum(),omitted_chars=x.full.str.len().sum()-x.model_text.str.len().sum(),
             within15=x.age_minutes.le(15).sum(),within30=x.age_minutes.le(30).sum(),
             within60=x.age_minutes.le(60).sum(),age_over24h=x.age_minutes.gt(1440).sum(),
             age_median_hours=x.age_minutes.median()/60,exact09=x.exact_session_cutoff.sum(),
             midnight_utc=x.midnight_utc.sum(),reused_url=x.repeated_url.sum(),
             **{k:int(x[k].sum()) for k in keep[8:]},
             **{k:v for k,v in coverage(t).items() if k in ["visible_share","I_share","days_lost_to_cap",
                      "days_lost_to_clip","metadata_only_assignments","clip_recovered_assignments"]}))
    counts=pd.DataFrame(records)
    write("periods",counts)
    sources=q.groupby(["period","publisher"]).agg(raw_ids=("article_id","size"),routed=("routed","sum"),
                     selected=("selected","sum"),first=(DAY,"min"),last=(DAY,"max")).reset_index()
    write("publishers",sources)
    month=q.assign(month=q[DAY].dt.strftime("%Y-%m")).groupby(["month","publisher"]).agg(
        raw_ids=("article_id","size"),selected=("selected","sum")).reset_index()
    write("monthly",month)
    print(counts.loc[counts.period.eq("v1")].to_string(index=False),flush=True)


def alpha_load(files):
    pilot=[]
    accepted=[]
    for f in sorted(ALPHA.glob("*.json")):
        files.append(f)
        data=json.loads(f.read_bytes())
        times=pd.to_datetime([x["time_published"] for x in data["feed"]],format="%Y%m%dT%H%M%S",utc=True)
        pilot.append(dict(file=f.name,rows=len(times),ceiling=ov.alpha_response_at_ceiling(data),
                          first=times.min(),last=times.max(),midnight_utc=int((times==times.normalize()).sum())))
        if not ov.alpha_response_at_ceiling(data) and "_ticker_" in f.stem:
            accepted.extend((f.stem.split("_")[-1],x) for x in data["feed"])
    write("alpha_pilot",pd.DataFrame(pilot))
    files.append(MARCH/"manifest.json")
    mf=json.loads(files[-1].read_bytes())
    march=[]
    slices=defaultdict(list)
    for item in mf["responses"]:
        f=MARCH/item["path"]
        if common.sha256_file(f)!=item["gzip_sha256"]: raise ValueError("Wrong Alpha hash")
        block=ov.load_gzip(f)
        if ov.alpha_response_at_ceiling(block): continue
        sym=item["ticker"]
        left,right=[pd.to_datetime(item[k],format="%Y%m%dT%H%M") for k in ("time_from","time_to")]
        slices[sym].append((left,right))
        for x in block["feed"]:
            stamp=ov.parse_time(x["time_published"]).replace(tzinfo=None)
            if not left<=stamp<right+pd.Timedelta(minutes=1): raise ValueError("Out of slice")
            march.append((sym,x))
    for symbol,intervals in slices.items():
        edge=pd.Timestamp("2026-03-01")
        for left,right in sorted(intervals):
            if left!=edge: raise ValueError("Noncontiguous Alpha query")
            edge=right+pd.Timedelta(minutes=1)
        if edge!=pd.Timestamp("2026-03-08"): raise ValueError("Short Alpha query")
    if len(march)!=mf["totals"]["accepted_feed_items"]: raise ValueError("Wrong Alpha article count")
    print("March covered",len(slices),set(mf["scope"]["tickers"])-set(slices),flush=True)
    return accepted,march


def article_frame(entries):
    frame=pd.DataFrame([dict(symbol=key,title=x["title"],url=ov.normalize_url(x["url"]),
                     description=x.get("summary") or "",utc=ov.parse_time(x["time_published"]),
                     publisher=x.get("source") or "") for key,x in entries])
    if frame.url.eq("").any(): raise ValueError("Alpha URL required")
    return frame


def query_frame(norm,stocks,left,right):
    x=norm[norm.utc.ge(left)&norm.utc.lt(right)].copy()
    x["symbol"]=x.query_tickers.str.split(";")
    x=x.explode("symbol")
    x=x[x.symbol.isin(stocks)]
    x["url"]=x.article_url.map(ov.normalize_url)
    return x


def exact_and_near(alpha,massive):
    """Compare unique Alpha URLs to Massive IDs in the matched query scope."""
    m=massive.drop_duplicates("article_id")
    a=alpha.drop_duplicates("url")
    urls=set(m.url)
    titles=set(m.title.map(ov.normalize_title))
    normalized=m.title.map(ov.normalize_title).tolist()
    times=m.utc.to_list()
    terms=[set(t.split()) for t in normalized]
    idx=defaultdict(set)
    for j,words in enumerate(terms):
        for word in words: idx[word].add(j)
    overlap=[]
    a_sources=a.publisher.value_counts()
    repeat=repeats(a.sort_values("utc").title,a.sort_values("utc").utc,
                   a.sort_values("utc").utc.dt.normalize(),6)
    for row in a.itertuples():
        t=ov.normalize_title(row.title)
        s=set(t.split())
        candidates=set()
        if len(s)>=6:
            for word in sorted(s,key=lambda w:len(idx.get(w,())))[:len(s)//5+1]:
                candidates.update(idx.get(word,()))
        near=any(abs(times[i]-row.utc)<=pd.Timedelta(hours=72) and len(terms[i])>=6 and similar(s,terms[i])
                 for i in candidates)
        overlap.append((row.url in urls,t in titles,near))
    matches=np.array(overlap)
    return dict(alpha_rows=len(alpha),massive_rows=len(massive),alpha_urls=len(a),massive_ids=len(m),
        alpha_sources=a.publisher.nunique(),massive_sources=m.publisher.nunique(),
        alpha_top_source=a_sources.index[0],alpha_top_rows=int(a_sources.iloc[0]),
        alpha_repeated_titles=int(repeat[:,0].sum()),alpha_exact_titles=int(repeat[:,1].sum()),
        alpha_midnight_utc=int(a.utc.eq(a.utc.dt.normalize()).sum()),
        same_url=int(matches[:,0].sum()),same_title=int(matches[:,1].sum()),
        url_or_title=int(matches[:,:2].any(axis=1).sum()),
        url_title_or_near=int(matches.any(axis=1).sum()))


def cross_provider(norm,sessions,aliases,files):
    pilot,march=alpha_load(files)
    stats=[]
    evidence=[]
    for tag,entries,start,stop in [("pilot_2024",pilot,"2024-01-01","2025-01-01"),
                                  ("march_2026",march,"2026-03-01","2026-03-08")]:
        alpha=article_frame(entries)
        symbols=sorted(alpha.symbol.unique())
        left,right=pd.Timestamp(start,tz="UTC"),pd.Timestamp(stop,tz="UTC")
        massive=query_frame(norm,symbols,left,right)
        stats.append(dict(period=tag,stocks=len(symbols),**exact_and_near(alpha,massive)))
        cutoffs=(sessions+pd.Timedelta(hours=9)).tz_localize(ZONE).tz_convert("UTC")
        # Both endpoints of the publication window must be inside the retrieved query slices.
        valid=sessions[(cutoffs < right)&(pd.Series(cutoffs).shift(1).ge(left).to_numpy())]
        if alpha.groupby("url")[["title","description","utc"]].nunique().gt(1).any().any():
            raise ValueError("Conflicting Alpha query copies")
        def ticker_days(q,delay=False,chars=512):
            q=q.copy()
            utc=q.utc
            if delay: utc=utc+pd.to_timedelta(utc.eq(utc.dt.normalize()).astype(int),unit="D")
            q[DAY]=dates_for(utc,sessions)
            q=q.loc[q[DAY].isin(valid)]
            return {(x.symbol,getattr(x,DAY)) for x in q.itertuples()
                    if has_name(x.title+"\n"+x.description[:chars],x.symbol,aliases)}
        a=ticker_days(alpha,True)
        m=ticker_days(massive,True)
        lead=alpha.drop_duplicates("url").publisher.value_counts().index[0]
        residual=ticker_days(alpha[alpha.publisher.ne(lead)],True)
        a_title=ticker_days(alpha,True,0)
        m_title=ticker_days(massive,True,0)
        for sym in symbols+["all"]:
            keys={(stock,d) for stock in symbols if sym in ("all",stock) for d in valid}
            evidence.append(dict(period=tag,stock=sym,stock_days=len(keys),first=valid.min(),last=valid.max(),
                    massive_visible=len(m&keys),alpha_visible=len(a&keys),both=len(m&a&keys),
                    new_alpha=len((a-m)&keys),new_massive=len((m-a)&keys),union=len((a|m)&keys),
                    alpha_ex_top=len(keys&residual),new_alpha_ex_top=len((residual-m)&keys),
                    alpha_title=len(keys&a_title),massive_title=len(keys&m_title)))
    write("overlap",pd.DataFrame(stats))
    write("cross_query",pd.DataFrame(evidence))
    print(pd.DataFrame(stats).to_string(index=False),flush=True)
    print(pd.DataFrame(evidence).query("stock=='all'").to_string(index=False),flush=True)


def main():
    files=[CAL,RULES,TARGETS,bench.MANIFEST]
    norm,sessions=massive(files)
    q,a,p,aliases=scoped(norm,sessions,files)
    align(p,files)
    archive_summary(norm,q,a,p,sessions)
    cross_provider(norm,sessions,aliases,files)
    outputs=[*ROOT.glob("*.csv"),*LOCAL.glob("*.parquet")]
    common.atomic_json(ROOT/"audit.json",dict(files={f.as_posix():common.sha256_file(f) for f in files+outputs},
        raw_massive_rows=int(norm.query_copy_count.sum()),normalized_massive_ids=len(norm),
        massive_in_period=len(q),selected=len(a),assignment_scope=len(p),archive_cutoff="2026-06-30",
        verified_early_publication=True,verified_first_seen=False,verified_vintage=False))


if __name__=="__main__":
    main()
