"""5F. Compare as-of article candidates with all raw Massive news on the shared calendar."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from scripts import news5_alpaca_fetch as fetch, news5_coverage as cov
from scripts import build_v2_semantic_corpus as corpus
from scripts.forecast_transfer import common, csv

ROOT=Path("experiments/forecast_transfer/news/providers/alpaca")
LOCAL=Path("outputs/forecast_transfer/news/providers/alpaca")
ROUTING=Path("outputs/forecast_transfer/news/routing/daily.parquet")
EARNINGS=Path("data/external/earnings_calendar/events.csv")
DAY=cov.DAY
THIN=fetch.THIN
END=pd.Timestamp("2026-06-30")
START=pd.Timestamp("2026-05-01")
WARM=pd.Timedelta(hours=72)
T0=pd.Timestamp("2026-04-24T00:00:00Z")
KGA=re.compile(r"\b(?:merck\s+(?:kgaa|kg aa|group|life science|millipore|electronics|healthcare)|darmstadt|emd serono|emd electronics|merck serono)\b",re.I)
EOG=re.compile(r"\b(?:eco\s+\(?atlantic|europa oil|eog resources (?:uk|canada))\b",re.I)


def collect(files):
    records=[]
    items=[]
    for month in fetch.WINDOWS:
        path=fetch.CACHE/month
        mf=path/"complete.json"
        files.append(mf)
        info=json.loads(mf.read_bytes())
        if info["config"]!=fetch.parameters(month) or not info["pages"]: raise ValueError("Changed request")
        data=[]
        for i,page in enumerate(info["pages"]):
            cache=path/page["filename"]
            if cache.name!=f"{i:03d}.json.gz" or fetch.digest(cache)!=page["sha256"]:
                raise ValueError("Invalid page")
            rows=json.loads(gzip.decompress(cache.read_bytes()))
            if len(rows)!=page["rows"] or page["has_next"]!=(i+1<len(info["pages"])):
                raise ValueError("Pagination incomplete")
            data.extend(rows)
        if len(data)!=info["count"] or len({r["id"] for r in data})!=len(data): raise ValueError("Invalid ID coverage")
        times=pd.DatetimeIndex([r["updated_at"] for r in data])
        config=info["config"]
        if len(times) and (not times.is_monotonic_increasing or times[0]<pd.Timestamp(config["start"])
                           or times[-1]>pd.Timestamp(config["end"])): raise ValueError("Review update ordering")
        records.append(dict(month=month,start=config["start"],end=config["end"],pages=len(info["pages"]),
                            articles=len(data),first_update=min(times,default=None),last_update=max(times,default=None)))
        if month=="2026-tail": items.extend(data)
        elif data: raise ValueError("Earlier coverage now available. Expand the matched comparison.")
    a=pd.DataFrame(items).rename(columns={"id":"key","headline":"title","summary":"description"})
    a["created"]=pd.to_datetime(a.created_at,format="ISO8601",utc=True)
    a["updated"]=pd.to_datetime(a.updated_at,format="ISO8601",utc=True)
    if a.updated.isna().any() or a.created.isna().any() or (a.created>a.updated).any():
        raise ValueError("Check returned version timestamps")
    a["key"]="A"+a.key.astype(str)
    return a,records


def massive():
    names=["provider_article_id","published_at_utc","title","description","article_url","publisher_name"]
    x=pd.read_csv(cov.NORMAL,usecols=names,keep_default_na=False)
    x=x.rename(columns={"provider_article_id":"key","article_url":"url","publisher_name":"source"})
    x["created"]=pd.to_datetime(x.published_at_utc,utc=True)
    x["updated"]=x.created
    x=x[x.created.between(T0,pd.Timestamp("2026-06-30T13:00Z"),inclusive="left")].copy()
    x["key"]="M"+x.key
    return x


def check_firm(stock,body):
    if stock=="EOG" and EOG.search(body): return False
    if stock=="MRK" and KGA.search(body): return False
    return True


def samples(a,stocks,aliases):
    """Apply the same legacy title, bounded excerpt and explicit-name test to both sources."""
    a=a.copy()
    a["alpaca"]=a.key.str.startswith("A")
    a["excerpt"]=a.description.fillna("").map(lambda x:corpus.bounded_description(x.strip())[0])
    a["text"]=a.title+"\n"+a.excerpt
    a["title_key"]=a.title.map(cov.ov.normalize_title)
    a["url_key"]=a.url.fillna("").map(cov.ov.normalize_url)
    a["domain"]=a.url.fillna("").map(lambda x:(urlsplit(x).hostname or "").lower().removeprefix("www."))
    if a.title_key.eq("").any() or a.key.duplicated().any(): raise ValueError("Missing key")
    a["named"]=[frozenset(t for t in stocks if cov.has_name(text,t,aliases)) for text in a.text]
    a["tags"]=[frozenset(set(v)&set(stocks)) if isinstance(v,list) else frozenset() for v in a.symbols]
    a["clean"]=[frozenset(t for t in names if check_firm(t,body)) for names,body in zip(a.named,a.text)]
    a["head"]=[frozenset(t for t in names if cov.has_name(text,t,aliases)) for names,text in zip(a.clean,a.title)]
    if any(not tags for tags in a.loc[a.alpaca,"tags"]): raise ValueError("Untagged response")
    return a.sort_values(["updated","key"]).reset_index(drop=True)


def timing(a,sessions,buffer):
    """Keep one publication interval per story. Do not reassign late edits as new stories."""
    day=cov.dates_for(a.created,sessions)
    cutoff=(day+pd.Timedelta(hours=9,minutes=-buffer)).tz_localize(cov.ZONE).tz_convert("UTC")
    b=a.assign(forecast_date=day,cutoff=cutoff)
    b["eligible"]=(b.created<b.cutoff)&(b.updated<b.cutoff)
    return b


def duplicate_map(a):
    """Candidates have to be observable by this cutoff and at most 72 hours apart."""
    vec=HashingVectorizer(n_features=2**19,stop_words="english",ngram_range=(1,2),
                          alternate_sign=False,norm="l2").transform(a.title+" "+a.text)
    terms=[set(k.split()) for k in a.title_key]
    output=[]
    lookup={}
    order=pd.DatetimeIndex(a.updated)
    urls=a.url_key.tolist()
    titles=a.title_key.tolist()
    valid=a.eligible.tolist()
    alpaca=a.alpaca.tolist()
    sources=a.source.tolist()
    firms=a.clean.tolist()
    step=200
    for start in range(0,len(a),step):
        stop=min(start+step,len(a))
        left=order.searchsorted(order[start]-WARM)
        right=order.searchsorted(order[stop-1]+WARM,side="right")
        sim=(vec[start:stop]@vec[left:right].T).toarray()
        for i in range(start,stop):
            if not a.alpaca.iat[i] or not a.eligible.iat[i] or a[DAY].iat[i]>END: continue
            entry={"key":a.key.iat[i],"internal":False,"cross":False,"issuer_duplicate":False,"exact_cross":False,
                   "best_cross":0.,"best_prior":0.,"best_source":"","url_cross":False}
            upper=min(order.searchsorted(order[i]+WARM,side="right"),order.searchsorted(a.cutoff.iat[i]))
            for j in range(order.searchsorted(order[i]-WARM),upper):
                if i==j or not valid[j]: continue
                internal=alpaca[j]
                if internal and i<j: continue
                score=float(sim[i-start,j-left])
                url=bool(urls[i] and urls[i]==urls[j])
                exact=bool(url or titles[i]==titles[j])
                headline=min(len(terms[i]),len(terms[j]))>=6 and cov.similar(terms[i],terms[j])
                # Control against unrelated templated reports sharing the same phrasing.
                entry["issuer_duplicate"]|=exact or (bool(firms[i]&firms[j]) and (headline or score>=.40))
                if internal:
                    if score>entry["best_prior"]:
                        entry["best_prior"]=score
                        lookup[(i,"prior")]=j
                    entry["internal"]|=exact or headline or score>=.40
                else:
                    if score>entry["best_cross"]:
                        entry["best_cross"]=score
                        lookup[(i,"cross")]=j
                        entry["best_source"]=sources[j]
                    entry["cross"]|=exact or headline or score>=.40
                    entry["exact_cross"]|=exact
                    entry["url_cross"]|=url
            output.append(entry)
    return pd.DataFrame(output).set_index("key"),lookup


def firm_days(a,ids,field,sets):
    return {(day,stock) for day,names in zip(a.loc[ids,DAY],a.loc[ids,field])
            for stock in names if stock in sets}


def panel(a,grid,dups,stocks):
    """Use all retrievable Massive IDs for the comparison, including discarded candidates."""
    primary=a.alpaca & a.eligible
    cross=a.key.isin(dups[dups.cross].index)
    repeated=a.key.isin(dups[dups.internal].index)
    issuer_duplicate=a.key.isin(dups[dups.issuer_duplicate].index)
    strict=a.key.isin(dups[(dups.best_cross>=.25)|(dups.best_prior>=.25)].index)
    overlap=set(a.loc[~a.alpaca,"domain"])
    q=grid.copy()
    base=~a.alpaca&a.eligible
    q["cohort"]=np.where(q.stock.isin(THIN),"thin","others")
    for label,mask,key in [
        ("massive",base,"clean"),("massive_raw",base,"named"),("alpaca_raw",primary,"named"),
        ("alpaca_tags",primary,"tags"),("alpaca",primary,"clean"),
        ("alpaca_clean",primary&~cross&~repeated,"clean"),
        ("issuer_screen",primary&~issuer_duplicate,"clean"),
        ("without_shared_domains",primary&~cross&~repeated&~a.domain.isin(overlap),"clean"),
        ("strict",primary&~cross&~repeated&~strict,"clean"),
        ("headline_only",primary&~cross&~repeated,"head")]:
        pairs=firm_days(a,mask,key,stocks)
        q[label]=[x in pairs for x in zip(q[DAY],q.stock)]
    q["added"]=q.alpaca_clean&~q.massive
    q["union"]=q.massive|q.alpaca_clean
    return q


def score(q):
    counts=q[["legacy","massive","massive_raw","alpaca_raw","alpaca_tags","alpaca","alpaca_clean",
              "added","union"]].sum().to_dict()
    for name in ["strict","headline_only","without_shared_domains","issuer_screen"]:
        counts["added_"+name]=int((q[name]&~q.massive).sum())
    return dict(n=len(q),days=q[DAY].nunique(),stocks=q.stock.nunique(),**counts)


def earnings_clock(a,du):
    """Timing diagnostic only. Link each confirmed period to an already released quarter."""
    events=pd.read_csv(EARNINGS,dtype=str,keep_default_na=False)
    events=events[(events.reported_date>="2026-01-01") & events.publication_time_et.ne("")].copy()
    events["release"]=pd.to_datetime(events.reported_date+" "+events.publication_time_et).dt.tz_localize(cov.ZONE)
    sample=a[a.title.str.contains(r"\breports\b.{0,50}\b(?:financial results|earnings)\b",case=False)]
    sample=sample[~sample.title.str.contains(r"\bGoldman Sachs BDC\b",case=False)]
    # In the downloaded sample, all headline fiscal periods correspond to the latest
    # already published release for the tagged company. Exclude the separate BDC issuer.
    if len(sample)!=31 or any(len(t)!=1 for t in sample.tags):
        raise ValueError("Review reporting periods in changed sample")
    result=[]
    for v in sample.itertuples():
        symbol=next(iter(v.tags))
        ts=v.created.tz_convert(cov.ZONE)
        row=events[events.stock.eq(symbol)&events.release.le(ts)].sort_values("release").iloc[-1]
        lag=(ts-row.release).total_seconds()/3600
        r=du.loc[v.key]
        result.append(dict(id=v.key,stock=symbol,forecast_date=v.forecast_date,reported=row.release,
                           fiscal_end=row.fiscal_end,fiscalai_et=ts,lag_hours=lag,
                           retained=not (r.internal or r.cross),issuer_retained=not r.issuer_duplicate))
    return pd.DataFrame(result)


def review(a,q,dups,lookup):
    """Deterministic sample of additional stock-days. Pick the latest qualifying article."""
    seen=set()
    accepted=set(dups[~dups.cross&~dups.internal].index)
    cells=set(zip(q.loc[q.added,DAY],q.loc[q.added,"stock"]))
    candidates=defaultdict(list)
    for i in reversed(a.index):
        if a.key.iat[i] not in accepted: continue
        day=a[DAY].iat[i]
        for t in a.clean.iat[i]:
            if (day,t) not in cells or (day,t) in seen: continue
            seen.add((day,t))
            h=hashlib.sha256(f"5F{day.date()}{t}".encode()).hexdigest()
            candidates[t].append((h,i))
    if seen!=cells: raise ValueError("Unaccounted additions")
    items=[]
    excerpts=[]
    for t in sorted(candidates):
        top=sorted(candidates[t])[:8 if t in THIN else 1]
        for _,i in top:
            b=a.loc[i]
            key=b.key
            label=f"{t}-{key[1:]}"
            prior=[a.loc[lookup[(i,k)]] if (i,k) in lookup else None for k in ("cross","prior")]
            row=dict(label=label,stock=t,day=b.forecast_date,source=b.domain,tag=t in b.tags,
                     headline=t in b["head"],nearest_massive=dups.loc[key,"best_cross"],
                     nearest_fiscal=dups.loc[key,"best_prior"])
            items.append(row)
            lines=[label,str(b.forecast_date.date()),b.text]
            for name,other in zip(["Massive","Earlier"],prior):
                lines.append(name+" "+(other.text if other is not None else "none"))
            excerpts.append(" | ".join(" ".join(v.split()) for v in lines))
    common.atomic_text(LOCAL/"review.txt","\n".join(excerpts)+"\n")
    sample=pd.DataFrame(items)
    read=pd.read_csv(ROOT/"readings.psv",sep="|",names=["label","category","reason"])
    if set(sample.label)!=set(read.label): raise ValueError("Changed sample, repeat review")
    return sample.merge(read,on="label",validate="1:1")


def main():
    files=[fetch.TARGETS,cov.NORMAL,cov.CAL,cov.RULES,ROUTING,EARNINGS,fetch.CACHE/"probe.json",
           Path("scripts/news5_alpaca.py"),Path("scripts/news5_alpaca_fetch.py"),ROOT/"readings.psv"]
    probe=json.loads((fetch.CACHE/"probe.json").read_bytes())[0]
    raw,requests=collect(files)
    targets=cov.d2.load_targets(fetch.TARGETS)
    aliases=cov.d2.build_aliases(targets,cov.d2.load_static_rules(cov.RULES,targets))
    stocks={t.ticker for t in targets}
    sessions=pd.DatetimeIndex([x.session_date for x in cov.d2.load_sessions(cov.CAL)])
    grid=pd.read_parquet(ROUTING,columns=cov.KEY+["visible"])
    grid=grid.loc[grid[DAY].between(START,END)].copy()
    grid["legacy"]=grid.pop("visible").gt(0)
    if len(grid)!=len(stocks)*len(sessions[(sessions>=START)&(sessions<=END)]) or grid.duplicated(cov.KEY).any():
        raise ValueError("Incomplete calendar")
    cutoff=pd.Timestamp("2026-06-30T13:00:00Z")
    raw=raw[raw.created.lt(cutoff)]
    joined=samples(pd.concat([raw,massive()],ignore_index=True),stocks,aliases)
    groups=[]
    totals=[]
    outputs={"windows":pd.DataFrame(requests)}
    for buffer in [0,15,60]:
        a=timing(joined,sessions,buffer)
        mask=a[DAY].between(START,END)
        named=a[mask&a.alpaca&a.eligible]
        du,lookup=duplicate_map(a)
        q=panel(a,grid,du,stocks)
        du=du.loc[named.key]
        providers=a.loc[mask&~a.alpaca&a.eligible,"source"].value_counts()
        totals.append(dict(buffer=buffer,created=int((mask&a.alpaca).sum()),eligible=len(named),
                           version_changed=int(named.updated.ne(named.created).sum()),
                           late_edit=int((mask&a.alpaca&~a.eligible&a.created.lt(a.cutoff)).sum()),
                           url_match=du.url_cross.sum(),exact_match=du.exact_cross.sum(),
                           cross=du.cross.sum(),within=du.internal.sum(),removed=(du.internal|du.cross).sum(),
                           tagged_count=sum(bool(t&n) for t,n in zip(named.tags,named.clean)),
                           names_count=sum(map(bool,named.clean)),massive=int(providers.sum()),
                           collisions=sum(len(t.difference(n)) for t,n in zip(named.named,named.clean)),
                           batch=int(named.created.dt.minute.isin([0,1,2,30,31,32]).sum())))
        for name,part in [("all",q),("thin",q[q.stock.isin(THIN)]),("others",q[~q.stock.isin(THIN)]),
                          ("after_first_week",q[q[DAY]>=pd.Timestamp("2026-05-11")]),
                          ("May",q[q[DAY].dt.month.eq(5)]),("June",q[q[DAY].dt.month.eq(6)]),
                          *list(q.groupby("sector")),*list(q.groupby("stock"))]:
            groups.append(dict(buffer=buffer,group=name,**score(part)))
        if buffer==0:
            if not q.legacy.equals(q.massive): raise ValueError("Review 5C baseline discrepancy")
            outputs["review"]=review(a,q,du,lookup)
            outputs["earnings"]=earnings_clock(named,du)
            outputs["daily"]=q
            outputs["publishers"]=pd.DataFrame([dict(massive_source=source,raw=n,
                nearest_cross_match=int(((du.best_source==source)&du.cross).sum())) for source,n in providers.items()])
            outputs["domains"]=named.domain.value_counts().rename_axis("site").reset_index(name="stories")
            outputs["days"]=named.groupby(DAY).agg(articles=("key","size"),first=("created","min"),last=("created","max")).reset_index()
            kept=named[["key",DAY,"created","updated","source","domain","title","excerpt","url"]].join(du,on="key")
            common.atomic_parquet(LOCAL/"matched.parquet",kept)
            files.extend([LOCAL/"matched.parquet",LOCAL/"review.txt"])
    outputs["coverage"]=pd.DataFrame(groups)
    outputs["articles"]=pd.DataFrame(totals)
    for name,table in outputs.items():
        dest=ROOT/(name+".csv")
        csv(dest,table)
        files.append(dest)
    info=dict(probe=probe,sources=sorted(raw.source.unique().tolist()),review_rows=len(outputs["review"]),
              human_review=False,first_receipt_verified=False,version_history_verified=False,
              files={p.as_posix():common.sha256_file(p) for p in files})
    common.atomic_json(ROOT/"audit.json",info)
    print(outputs["articles"].to_string(index=False))
    print(outputs["coverage"][outputs["coverage"].group.isin(['all','thin','others','May','June','after_first_week']+THIN)]
          .to_string(index=False))


if __name__=="__main__":
    main()
