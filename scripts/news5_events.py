"""5A. Event visibility in the archived Massive stories. No learned signal or forecast fit."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

from scripts import jump_news as news, selection_benchmark as anchor
from scripts.forecast_news_audit import ARTICLES,SELECTED,SOURCE
from scripts.forecast_transfer import OUT,ROOT,csv,common

DEST=ROOT/"news/events"
CACHE=OUT/"news/events"
DAY="forecast_date"
ZONE="America/New_York"
ID="provider_article_id"
BEGIN=pd.Timestamp("2024-07-01")
END=pd.Timestamp("2026-06-30")
RELEASE=ROOT/"macro/input_audit/availability.csv"
# BLS screen reviewed on the local timestamped snapshot. All ten-digit prefixes must
# be unique among candidates. "Conflict" includes a release headline with a preview
# description or opposing direction of the same market in the two fields.
READINGS={
    "eed06eaa68":"both", "705cf4bf3b":"both", "39cd822d28":"both",
    "5325ee3b18":"both", "ea6e393e2b":"both", "e21ecd5a7e":"both",
    "9c803fa6f2":"stale_preview", "e619997846":"preview_only",
    "4443708975":"stale_preview", "24e95a8113":"stale_preview",
    "54d7830b82":"stale_preview", "9cd1275e61":"opposite_market",
    "32984433d7":"unrelated", "399ab8694d":"stale_preview",
    "33a31a4296":"both", "9324565208":"stale_preview", "3811be5fd1":"headline_only",
    "6af8f5a30a":"stale_preview", "340a6b89e6":"preview_only",
}
PATTERNS={
    "cpi":r"\bcpi\b|consumer.price|inflation",
    "ppi":r"\bppi\b|producer.price|wholesale.inflation|producer.inflation|wholesale.price",
    "jobs":r"jobs?\b|employment|payrolls?|labor market|jobless|unemploy",
    "fed":r"\bfed\b|federal reserve|rate cut|rate hike|powell|fomc|interest rates|rate decision|monetary policy|rates steady|central bank",
}
SPOT=["54c98c21f0","44aa641380","9f9c582263","6c6b901c2c","555f386a46","661162a12c","4a34f5e8d2",
      "12664169d1","c35d69e743","60e9a47c05","b65227e965","54d7830b82"]


def merge_articles():
    a,sessions,closes=news.load()
    first=sessions.get_loc(BEGIN)
    dates=sessions[first:]
    if dates.max()!=END or len(dates)!=501:
        raise ValueError("Unexpected trading calendar")
    # The final date has no subsequent scored day. Use through the final close only
    # for an after-cutoff diagnostic. No later article can be a candidate.
    a=a[a.publication.lt(closes[-1])]
    d=news.assign(a,sessions,closes,first)
    d=d.rename(columns={"title":"raw_title"})
    sem=pd.read_parquet(ARTICLES,columns=[ID,DAY,"published_at_utc","model_text"])
    sem[DAY]=pd.to_datetime(sem[DAY])
    sem=sem[sem[DAY].isin(dates)]
    c=pd.read_parquet(SELECTED,columns=["assignment_id","article_id",DAY,"sector","target_ticker"])
    c[DAY]=pd.to_datetime(c[DAY])
    c=c[c[DAY].isin(dates)].rename(columns={"article_id":ID,"target_ticker":"stock"})
    assignment=pq.read_table(SOURCE,columns=["assignment_id","roles.direct"]).rename_columns(
        ["assignment_id","visible"]).to_pandas()
    c=c.merge(assignment,on="assignment_id",how="left",validate="1:1")
    if c.visible.isna().any(): raise ValueError("Unmatched stock assignment")
    reach=c.groupby([DAY,ID]).sector.nunique().rename("sectors")
    d=d.merge(sem,on=[ID,DAY,"published_at_utc"],how="left",validate="1:1")
    d=d.join(reach,on=[DAY,ID],validate="1:1")
    d["sectors"]=d.sectors.fillna(0).astype(int)
    d["semantic"]=d.model_text.notna()
    d["selected"]=d.sectors.gt(0)
    if (d.semantic.sum()!=len(sem) or d.selected.sum()!=len(reach)
            or (d.selected&~d.semantic).any()):
        raise ValueError("Article or time mismatch")
    meet=d.raw_title+" . "+d.description.fillna("")
    d["headline"]=broad(d.raw_title)
    d["excerpt"]=broad(meet)
    d["model_cue"]=d.selected&broad(d.model_text.fillna(""))
    d["trade"]=d.raw_title.str.contains(news.TRADE)
    d["fresh"]=d.afterclose&d.headline&~d.raw_title.str.contains(news.PREVIEW)&~d.raw_title.str.contains(news.ROUTINE)
    # Explicitly isolate articles in [09:00 local, regular close) for diagnosis.
    late=a.copy()
    late[DAY]=late.publication.dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize()
    late=late[late[DAY].isin(dates)].copy()
    close_map=pd.Series(closes,index=sessions)
    late=late[late.publication.ge((late[DAY]+pd.Timedelta("9h")).dt.tz_localize(ZONE))
              &late.publication.lt(late[DAY].map(close_map))]
    late=late[broad(late.title)].groupby(DAY).size()
    return d,c,dates,late


def broad(text):
    """Same lexical umbrella as the jump study's title cue. Relevance is not assured."""
    return (text.str.contains(news.FED)|text.str.contains(news.ECONOMY)|text.str.contains(news.TRADE)
            |(text.str.contains(news.MARKET)&(text.str.contains(news.STRESS)|text.str.contains(news.DOWN))))


def aggregate(d,dates,late):
    day=pd.DataFrame(index=dates.rename(DAY))
    for name,mask in {
        "articles":d.selected,"raw":d.headline,"semantic":d.headline&d.semantic,
        "selected":d.headline&d.selected,"after_close":d.headline&d.selected&d.afterclose,
        "selected_0845":d.headline&d.selected&d.age.gt(.25),"to_all":d.headline&d.sectors.eq(5),
        "fresh":d.fresh&d.selected,"trade":d.trade&d.selected,"source_text":d.excerpt,
        "selected_text":d.model_cue,
    }.items():
        day[name]=mask.groupby(d[DAY]).sum().reindex(dates,fill_value=0).astype(int)
    day["intraday_only"]=late.reindex(dates,fill_value=0).gt(0)&day.raw.eq(0)
    day["lost_all"]=day.raw.gt(0)&day.selected.eq(0)
    return day


def releases(d):
    schedule=pd.read_csv(RELEASE,parse_dates=[DAY])
    schedule=schedule[schedule[DAY].between(BEGIN,END)]
    records,labels=[],[]
    counts=set()
    for r in schedule.itertuples():
        kind=r.kind
        start=pd.Timestamp(r.release_date+(" 14:00" if kind=="fed" else " 08:30"),tz=ZONE)
        finish=(r.forecast_date+pd.Timedelta("9h")).tz_localize(ZONE)
        a=d[d[DAY].eq(r.forecast_date)&d.publication.ge(start)&d.publication.lt(finish)].copy()
        total=len(a)
        a=a[(a.raw_title+" "+a.description.fillna("")).str.contains(PATTERNS[kind],case=False)].copy()
        ids=a[ID].str[:10]
        if kind=="fed":
            a["status"]="fed_mention"
        else:
            a["status"]=ids.map(READINGS)
            if a.status.isna().any() or ids.duplicated().any() or set(ids)&counts:
                raise ValueError("Re-review BLS candidates "+str(ids[a.status.isna()].tolist()))
            counts.update(ids)
        # Fed counts are lexical only. BLS distinguishes apparent release news from
        # a preview or a general discussion without the announcement.
        response=~a.status.isin(["unrelated","preview_only"])
        conflict=a.status.isin(["stale_preview","opposite_market"])
        notes=pd.DataFrame(dict(kind=kind,release_date=r.release_date,forecast_date=r.forecast_date,
            article_id=a[ID],published_et=a.publication.dt.tz_convert(ZONE).astype(str),status=a.status,
            updated=a.raw_title.str.contains(r"\bupdated\b",case=False),sectors=a.sectors,
            minutes_to_cutoff=60*a.age,query_tickers=a.query_tickers))
        labels.append(notes)
        records.append(dict(kind=kind,release_date=r.release_date,forecast_date=r.forecast_date,
            after_release=total,topic=len(a),raw=int(response.sum()),
            selected=int((response&a.selected).sum()),selected_0845=int((response&a.selected&a.age.gt(.25)).sum()),
            conflict=int(conflict.sum()),selected_conflict=int((a.selected&conflict).sum()),
            consistent_selected=int((response&a.selected&~conflict).sum()),
            strict_selected=int((response&a.selected&~conflict&~notes.updated).sum())))
    if counts!=set(READINGS) or len(records)!=85: raise ValueError("Unexpected report universe")
    result=pd.DataFrame(records)
    # Only BLS topics were double-read for headline and description agreement.
    fields=["conflict","selected_conflict","consistent_selected","strict_selected"]
    result[fields]=result[fields].astype("Int64")
    result.loc[result.kind.eq("fed"),fields]=pd.NA
    return result,pd.concat(labels,ignore_index=True)


def match(days,case,horizon):
    """Match once by weekday and half, minimizing total days apart. Exclude all
    ordinary control windows that overlap any case or any positive jump window."""
    offsets=days.session.to_numpy()
    blocked=offsets[(case|days.jump).to_numpy()]
    clear=(np.abs(offsets[:,None]-blocked)>=horizon).all(axis=1)
    pairs=[]
    for (fold,weekday),cases in days[case].groupby(["fold",days[case].index.weekday]):
        pool=days[clear&days.fold.eq(fold)&(days.index.weekday==weekday)]
        dist=np.abs((cases.index.to_numpy()[:,None]-pool.index.to_numpy())/np.timedelta64(1,"D"))
        i,j=linear_sum_assignment(dist)
        if len(i)!=len(cases): raise ValueError(f"Insufficient controls at {fold} weekday {weekday}")
        pairs.extend(zip(cases.index[i],pool.index[j]))
    matched=pd.DataFrame(pairs,columns=["event","control"]).sort_values("event")
    if matched.event.nunique()!=case.sum() or matched.control.nunique()!=len(matched):
        raise ValueError("Repeated matches")
    return matched


def paired(day,case,horizon,group):
    chosen=match(day,case,horizon)
    stats=[]
    for cue in ["raw","semantic","selected","selected_0845","after_close","to_all","fresh","trade",
                "source_text","selected_text","intraday_only","lost_all"]:
        left=day.loc[chosen.event,cue].reset_index(drop=True)
        right=day.loc[chosen.control,cue].reset_index(drop=True)
        stats.append(dict(group=group,horizon=horizon,metric=cue,pairs=len(chosen),
            event_dates=left.gt(0).sum(),control_dates=right.gt(0).sum(),
            event_only=(left.gt(0)&right.eq(0)).sum(),control_only=(right.gt(0)&left.eq(0)).sum(),
            event_mean=left.mean(),control_mean=right.mean()))
    return pd.DataFrame(stats),chosen.assign(group=group,horizon=horizon)


def within_sector(p,c):
    """Contrast the largest absolute company-specific errors to their peers on that morning."""
    keys=[DAY,"sector","stock"]
    direct=c[c.visible].groupby(keys).size()
    x=p[~p.protected].join(direct.rename("direct"),on=keys)
    x["direct"]=x.direct.fillna(0).astype(int)
    x["seen"]=x.direct.gt(0)
    by=x.groupby(keys[:2])
    # Require at least three companies in the sector. Two absolute deviations would tie.
    x=x[by.stock.transform("size").ge(3)].copy()
    by=x.groupby(keys[:2])
    x["distance"]=(x.resid-by.resid.transform("mean")).abs()
    x["greatest"]=x.distance.eq(by.distance.transform("max"))
    multi=by.greatest.transform("sum").ne(1)
    x=x[~multi].copy()
    # Use the largest tenth of these within-industry misses separately in every half.
    largest=x[x.greatest]
    large=largest.distance.ge(largest.groupby("fold").distance.transform("quantile",q=.9))
    keys=keys[:2]
    top=largest.set_index(keys).assign(large=large.to_numpy())
    top=top.join(x[~x.greatest].groupby(keys).seen.mean().rename("others"))
    if top.others.isna().any(): raise ValueError("Missing peers")
    for label,rows in [("all",top),("top_decile",top[top.large])]:
        yield dict(target=p.target.iat[0],subset=label,sector_days=len(rows),dates=rows.reset_index()[DAY].nunique(),
                   visible=int(rows.seen.sum()),fraction=rows.seen.mean(),peers=rows.others.mean())


def main():
    d,c,dates,late=merge_articles()
    files=[news.ARTICLES,news.MANIFEST,news.cal.cal.CAL,ARTICLES,SOURCE,SELECTED,RELEASE,anchor.MANIFEST]
    signals=aggregate(d,dates,late)
    report,notes=releases(d)
    articles=d[d[ID].str[:10].isin(SPOT)].copy()
    if len(articles)!=len(SPOT): raise ValueError("Changed article sample")
    trace=articles.assign(published_et=articles.publication.dt.tz_convert(ZONE).astype(str))[
        [ID,"published_et",DAY,"selected","sectors","semantic","query_tickers","headline","model_cue"]]
    # Reach through the routing and timing stages, separately for all SPY-only articles.
    paths=[]
    for label,scope in [("all",d),("spy_only",d[d.query_tickers.eq("SPY")]),("other",d[d.query_tickers.ne("SPY")])]:
        for key in ["all","headline","fresh","trade"]:
            a=scope if key=="all" else scope[scope[key]]
            paths.append(dict(scope=label,rule=key,raw=len(a),semantic=a.semantic.sum(),
                              selected=a.selected.sum(),one_sector=a.sectors.eq(1).sum(),
                              all_five=a.sectors.eq(5).sum(),updated=a.raw_title.str.contains(r"\bupdated\b",case=False).sum()))
    jumps,matches,summaries,companies,daily=[],[],[],[],[]
    for h in [1,5]:
        market_file=OUT/f"jumps/market{h}.parquet"
        files.append(market_file)
        market=pd.read_parquet(market_file,columns=[DAY,"change"]).set_index(DAY)
        for ref in ["etf","loo"]:
            t=f"t{1 if h==1 else 2}_{ref}"
            path=OUT/f"selection/panel/{t}.parquet"
            files.extend([path,anchor.DATA/f"{t}.csv"])
            q=anchor.attach(pd.read_parquet(path,columns=anchor.KEY+[
                "end_date","jump","session","actual_fisher_z","extended"]),t)
            q["resid"]=q.benchmark_z-q.actual_fisher_z
            companies.extend(within_sector(q,c))
            day=q.assign(mse=q.resid**2).groupby(DAY).agg(dict(
                fold="first",session="first",jump="first",end_date="first",mse="mean"))
            day=day.join(signals).join(market)
            if day.isna().any().any() or not day.jump.equals(day.change.ge(.15)):
                raise ValueError("Incompatible labels")
            day["large"]=day.mse.ge(day.groupby("fold").mse.transform("quantile",q=.90))
            day["first_jump"]=day.jump&day.session.sub(day.session.where(day.jump).ffill().shift()).fillna(1000).gt(h)
            if (int(day.jump.sum()),int(day.first_jump.sum()))!={1:(40,38),5:(23,8)}[h]:
                raise ValueError("Changed jump definitions")
            daily.append(day.reset_index().assign(target=t))
            cases={"error_"+t:day.large}
            if ref=="etf":
                cases.update(jump=day.jump,episode_start=day.first_jump,extreme=day.change.ge(.25))
                jumps.append(day.loc[day.jump].drop(columns=["mse","large"]).reset_index().assign(horizon=h))
            for label,case in cases.items():
                stats,pairs=paired(day,case,h,label)
                matches.append(pairs)
                summaries.append(stats)
    for name,table in {"releases":report,"release_articles":notes,"routes":paths,"trace":trace,
                       "jumps":pd.concat(jumps),"matched":pd.concat(summaries),"pairs":pd.concat(matches),
                       "company":companies}.items():
        path=DEST/f"{name}.csv"
        csv(path,table)
        files.append(path)
    for name,table in [("daily",pd.concat(daily,ignore_index=True)),
                       ("availability",d[[ID,DAY,"publication","age","selected","semantic","sectors",
                                           "headline","afterclose","fresh","trade","model_cue"]])]:
        path=CACHE/f"{name}.parquet"
        common.atomic_parquet(path,table)
        files.append(path)
    common.atomic_json(DEST/"audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in files},
                        dates=len(dates),articles=len(d),selected=int(d.selected.sum()),targets=4,
                        paired_dates=sum(len(m) for m in matches),releases=len(report)))


if __name__=="__main__":
    main()
