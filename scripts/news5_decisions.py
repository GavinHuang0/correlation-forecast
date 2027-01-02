"""Audit the 5D judgments and compare visible company names with central involvement."""
from pathlib import Path
from collections import defaultdict
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import HashingVectorizer

from scripts.news5_reference import (ROOT, LOCAL, KEY, PERIODS, COUNTS, prior, cov, digest,
                                      common, csv, canon)

ROUTE = LOCAL.parent / "routing"
FIELDS = {"event":"OPMX", "scope":"FSMX", "status":"FAOX", "novelty":"NURCX",
          "surprise":"HLISX", "materiality":"HLX", "conflict":"YN", "prior":"ETDX"}
ATTRS = [*FIELDS,"firms"]


def decode(line, symbols, has_context):
    key, code, tickers, why = line.split("|")
    if len(code)!=len(FIELDS) or not why.strip():
        raise ValueError(key)
    r=dict(zip(FIELDS,code))
    if any(r[k] not in FIELDS[k] for k in FIELDS):
        raise ValueError("Bad field "+key)
    if (r["prior"]!="X")!=has_context or (r["novelty"] in "UR")!=(r["prior"]=="E"):
        raise ValueError("Inconsistent earlier evidence "+key)
    tick=[] if tickers=="-" else tickers.split("+")
    if len(set(tick))!=len(tick) or not set(tick)<=symbols:
        raise ValueError("Bad tickers "+key)
    return dict(**r,firms="+".join(sorted(tick)) or "-",reason=why)


def read_answers(file, col, symbols, relevant):
    result={}
    for line in file.read_text(encoding="utf8").splitlines():
        key=line.split("|",1)[0]
        if key in result or key not in relevant:
            raise ValueError(f"Unexpected decision {file} {key}")
        result[key]=decode(line,symbols,bool(relevant[key]))
    if set(result)!=set(relevant): raise ValueError("Incomplete "+col)
    return result


def concordance(a,b):
    """Cohen's kappa and positive agreement. Constant calls have undefined kappa."""
    a,b=pd.Series(a),pd.Series(b)
    actual=float(a.eq(b).mean())
    expected=float(a.value_counts(normalize=True).mul(b.value_counts(normalize=True),fill_value=0).sum())
    return dict(n=len(a),matches=int(a.eq(b).sum()),agreement=actual,
                kappa=(actual-expected)/(1-expected) if expected<1-1e-10 else None)


def agreement(reps):
    def tab(title,key,rows):
        x=[key(p) for p,_ in rows]
        y=[key(q) for _,q in rows]
        result=dict(field=title,**concordance(x,y))
        if isinstance(x[0],bool):
            twice=sum(a and b for a,b in zip(x,y))
            tot=sum(x)+sum(y)
            result.update(a_positive=sum(x),b_positive=sum(y),both_positive=twice,
                          positive_agreement=2*twice/tot if tot else None)
        return result
    scores=[tab(field,lambda x:x[field],reps) for field in ATTRS]
    for name,key in {
        "novel_fact":lambda x:x["status"]=="F" and x["novelty"] in "NU",
        "same_event":lambda x:x["prior"]=="E",
        "surprise_present":lambda x:x["surprise"]!="X",
        "material":lambda x:x["materiality"]=="H",
        "conflicting":lambda x:x["conflict"]=="Y",
        "any_firm":lambda x:x["firms"]!="-",
        "macro_scope":lambda x:x["scope"]=="M",
        "review_flag":lambda x:signal(x),
    }.items(): scores.append(tab(name,key,reps))
    context=[(x,y) for x,y in reps if x["prior"]!="X"]
    scores.append(tab("prior_with_context",lambda x:x["prior"],context))
    scores.append(tab("same_event_with_context",lambda x:x["prior"]=="E",context))
    return pd.DataFrame(scores)


def signal(x):
    """Candidate for further review only. Surprise remains a different question."""
    return (x["status"]=="F" and x["novelty"] in "NU" and x["materiality"]=="H"
            and x["conflict"]=="N")


def labels(m,d):
    targets=cov.d2.load_targets(cov.TARGETS)
    aliases=cov.d2.build_aliases(targets,cov.d2.load_static_rules(cov.RULES,targets))
    symbols={t.ticker for t in targets}
    answers={}
    for col in ("a","b"):
        use=m[m[col]!=""]
        if use[col].duplicated().any(): raise ValueError("Repeated reviewer ID")
        answers.update(read_answers(ROOT/(col+".psv"),col,symbols,dict(zip(use[col],use.context_id))))
    reps=[]
    disputed={}
    diff={}
    for row in m.itertuples():
        if bool(row.a and row.b)!=row.replicate or not (row.a or row.b):
            raise ValueError("Bad replicate flag")
        if row.replicate:
            a,b=answers[row.a],answers[row.b]
            reps.append((a,b))
            diff[row.a]="|".join(k for k in ATTRS if a[k]!=b[k])
            if diff[row.a]: disputed[row.a]=row.context_id
    decisions=read_answers(ROOT/"decisions.psv","adjudication",symbols,disputed)
    data=[]
    for row in m.itertuples():
        record=decisions.get(row.a,answers[row.a or row.b])
        check=d.loc[row.uid]
        for t in firms(record["firms"]):
            if not cov.has_name(check.title+"\n"+check.excerpt,t,aliases):
                raise ValueError("Unsupported ticker "+row.uid+" "+t)
        if row.assigned_stock and not cov.has_name(check.title+"\n"+check.excerpt,row.assigned_stock,aliases):
            raise ValueError("Missing issuer "+row.uid)
        data.append(dict(**record,adjudicated=row.a in disputed,disputed=diff.get(row.a,""),
                         review_flag=signal(record)))
    return pd.concat([m,pd.DataFrame(data)],axis=1),agreement(reps)


def firms(s):
    return set(s.split("+")) if s!="-" else set()


def verify_sample(m,d):
    if m.uid.duplicated().any() or d.index.has_duplicates or len(m)!=320:
        raise ValueError("Repeated or missing article")
    if set(d.index)!=set(m.uid)|set(m.context_id[m.context_id.ne("")]):
        raise ValueError("Incomplete article evidence")
    if set(m.split)!=set(PERIODS): raise ValueError("Bad dates")
    focal=d.loc[m.uid]
    if focal.prior_review.any() or any(focal[k].duplicated().any() for k in
                                      ["canon","normalized_title_cluster_id","url_sha256","body"]):
        raise ValueError("Reused evidence")
    if any(digest(y.title+"\n"+y.excerpt)!=x.text_hash or y.published_at_utc!=x.published
           for x,y in zip(m.itertuples(),focal.itertuples())): raise ValueError("Excerpt mismatch")
    for split,(start,end) in PERIODS.items():
        part=m[m.split.eq(split)]
        view=d.loc[part.uid]
        if not ((view.date>=start)&(view.date<end)).all() or part.stratum.value_counts().to_dict()!=COUNTS:
            raise ValueError("Wrong period or quotas")
        if part.assigned_stock.replace("",pd.NA).nunique()!=30:
            raise ValueError("Issuer coverage")
    ctx=m[m.context_id.ne("")]
    age=d.loc[ctx.uid,"utc"].reset_index(drop=True)-d.loc[ctx.context_id,"utc"].reset_index(drop=True)
    if not (age.gt(pd.Timedelta(0))&age.le(pd.Timedelta(days=7))).all():
        raise ValueError("Noncausal link")
    for split in PERIODS:
        sub=m[m.split==split]
        refs=set(sub.uid)|set(sub.context_id)-{""}
        if split=="development": previous=d.loc[sorted(refs)].utc.max()
        elif d.loc[sorted(refs)].utc.min()<=previous: raise ValueError("Cross-period sources")
    old=list(prior.rows("benchmark"))
    if set(focal.body)&{canon(z["article_text"][:512]) for z in old}:
        raise ValueError("5B overlap")


def clusters(m,d):
    """Components of lexical near-matches and shared context, independent of labels."""
    x=d.sort_index()
    def cosines(text):
        mat=HashingVectorizer(ngram_range=(1,2),n_features=2**19,stop_words="english",
                              alternate_sign=False,norm="l2").transform(text)
        return (mat@mat.T).toarray()
    title=cosines(x.title)
    full=cosines(x.title+" "+x.title+" "+x.excerpt)
    edges=(title>=.60)|(full>=.40)
    for row in m[m.context_id.ne("")].itertuples():
        i,j=x.index.get_loc(row.uid),x.index.get_loc(row.context_id)
        edges[i,j]=edges[j,i]=True
    _,labels=connected_components(csr_matrix(edges),directed=False)
    components=pd.Series(labels,index=x.index)
    # Keep the earlier examples intact. Only evaluation units with no connected training input qualify.
    out=m[["uid","split","context_id"]].copy()
    out["component"]=out.uid.map(components)
    out["cross_period"]=out.component.isin(out.loc[out.split=="development","component"]) & (
        out.component.isin(out.loc[out.split=="evaluation","component"]))
    out["old_context"]=out.context_id.isin(x.index[x.prior_review])
    out["primary"]=~(out.cross_period & out.split.eq("evaluation"))
    out["strict"]=out.primary&~out.old_context
    tr=out[(out.split=="development")&out.primary]
    te=out[(out.split=="evaluation")&out.primary]
    if set(tr.component)&set(te.component): raise ValueError("Cross-split neighbors")
    return out


def route_check(z,d):
    """Article-ticker candidate precision and recall on the same model-visible input."""
    a=pd.read_parquet(ROUTE/"articles.parquet").set_index("article_id")
    roles=pd.read_parquet(ROUTE/"assignments.parquet",
                          columns=["article_id","stock","old_named","visible","common_named","tag_only"])
    evidence=defaultdict(dict)
    for role in ("old_named","visible","common_named","tag_only"):
        evidence[role]=roles[roles[role]].groupby("article_id").stock.agg(set).to_dict()
    raw=pq.read_table(cov.old.SOURCE,columns=["article_id","target_ticker","roles.direct"]).rename_columns(
        ["article_id","stock","visible"]).to_pandas()
    raw=raw[raw.visible & raw.article_id.isin(a.index)]
    evidence["uncapped"]=raw.groupby("article_id").stock.agg(set).to_dict()
    records=[]
    for row in z.itertuples():
        current=d.loc[row.uid]
        key=current[KEY]
        if key not in a.index: continue
        info=a.loc[key]
        if info.publication!=current.utc or info.headline!=current.title: raise ValueError("Archive mismatch")
        actual=firms(row.firms)
        record=dict(uid=row.uid,split=row.split,stratum=row.stratum,selected=info.selected,in_queue=info.primary,
                    restored=info.restored,equal=info.description==current.excerpt,
                    market=info.market_candidate,wide=info.wide,broad=info.broad,reference=len(actual),
                    market_scope=row.scope=="M",market_review=row.scope=="M" and row.review_flag,
                    any_review=row.review_flag)
        record["missed"]="+".join(sorted(actual-evidence["visible"].get(key,set()))) or "-"
        record["extra"]="+".join(sorted(evidence["uncapped"].get(key,set())-evidence["visible"].get(key,set()))) or "-"
        if not evidence["visible"].get(key,set())<=evidence["uncapped"].get(key,set()):
            raise ValueError("Uncapped ledger lost a selected firm")
        for name,lookup in evidence.items():
            cand=lookup.get(key,set())
            record[name]=len(cand)
            record[name+"_central"]=len(actual&cand)
        records.append(record)
    tab=pd.DataFrame(records)
    results=[]
    for match,sub in [("identical",tab[tab.equal]),("all_in_grid",tab)]:
        for s,group in [("all",sub),("uniform",sub[sub.stratum=="uniform"]),
                         ("development",sub[sub.split=="development"]),("evaluation",sub[sub.split=="evaluation"])]:
            for method in evidence:
                n=int(group[method].sum())
                tp=int(group[method+"_central"].sum())
                count=int(group.reference.sum())
                results.append(dict(input=match,subset=s,method=method,articles=len(group),candidates=n,
                                    central=tp,reference=count,precision=tp/n if n else None,
                                    recall=tp/count if count else None))
    keep=roles[roles.visible]
    extra=raw.merge(keep[["article_id","stock"]],on=["article_id","stock"],how="left",
                    validate="1:1",indicator=True)
    extra=extra[extra._merge=="left_only"].copy()
    extra["in_queue"]=extra.article_id.map(a.primary)
    extra["forecast_date"]=extra.article_id.map(a.forecast_date)
    inventory=extra.groupby("stock").agg(links=("article_id","size"),days=("forecast_date","nunique"),
                                          already_in_queue=("in_queue","sum")).reset_index()
    return tab,pd.DataFrame(results),inventory


def paired(tab,labels):
    """Paired changes on matched article components. The sample is enriched by design."""
    rows=[]
    m=tab[tab.equal].merge(labels[["uid","component"]],on="uid",validate="1:1")
    for sample,g in [("all",m),("uniform",m[m.stratum=="uniform"]),("evaluation",m[m.split=="evaluation"])]:
        data=g.groupby("component")[["reference","old_named","old_named_central","visible",
                                     "visible_central","uncapped","uncapped_central"]].sum()
        k=len(data)
        counts=np.random.default_rng(5104).multinomial(k,np.full(k,1/k),size=4000)
        totals=pd.DataFrame(np.vstack([np.ones(k),counts])@data.to_numpy(),columns=data.columns)
        for method,base in [("visible","old_named"),("uncapped","visible")]:
            for metric in ["recall","precision"]:
                def rates(name):
                    den=totals["reference" if metric=="recall" else name]
                    return totals[name+"_central"]/den.replace(0,np.nan)
                diff=rates(method)-rates(base)
                lo,hi=diff.iloc[1:].quantile([.025,.975])
                rows.append(dict(sample=sample,components=k,method=method,base=base,metric=metric,
                                 delta=diff.iloc[0],lo=lo,hi=hi,valid=diff.iloc[1:].count()))
    return pd.DataFrame(rows)


def review_market(z,d):
    focus=z[z.scope.eq("M") & z.review_flag].copy()
    focus["key"]=focus.a.where(focus.a.ne(""),focus.b)
    notes=pd.read_csv(ROOT/"market_review.psv",sep="|",names=["key","lead","comparison","detail"],
                      keep_default_na=False)
    if set(notes.key)!=set(focus.key): raise ValueError("Missing market decision")
    out=focus.merge(notes,on="key",validate="1:1")
    if not out.comparison.eq("none").equals(out.surprise.eq("X")):
        raise ValueError("Surprise review mismatch")
    clock=pd.read_parquet(ROUTE/"articles.parquet",columns=["article_id","forecast_date","age","restored","market_candidate"])
    out["article_id"]=out.uid.map(d[KEY])
    out=out.merge(clock,on="article_id",how="left",validate="1:1")
    out["published_et"]=out.uid.map(d.utc).dt.tz_convert(cov.ZONE).astype(str)
    return out[["uid","split","lead","comparison","detail","published_et","forecast_date","age","market_candidate","restored"]]


def tables(z,d):
    base=z.copy()
    base["headline_cue"]=base.uid.map(d.broad)
    base["expectation_cue"]=base.uid.map(d.expectations)
    base["similarity_40"]=base.similarity.ge(.4)
    summary=[]
    for split in ["all",*PERIODS]:
        chosen=base if split=="all" else base[base.split.eq(split)]
        for subset,q in [("all",chosen),("primary",chosen[chosen.primary]),("strict",chosen[chosen.strict]),
                         *list(chosen.groupby("stratum"))]:
            summary.append(dict(split=split,subset=subset,n=len(q),dates=q.uid.map(d.date).nunique(),
                        central=q.firms.ne("-").sum(),assigned_central=sum(t in firms(f) for t,f in zip(q.assigned_stock,q.firms) if t),
                        with_context=q.context_id.ne("").sum(),repeat=q.novelty.eq("R").sum(),update=q.novelty.eq("U").sum(),
                        factual=q.status.eq("F").sum(),novel=q.novelty.eq("N").sum(),commentary=q.novelty.eq("C").sum(),
                        material=q.materiality.eq("H").sum(),conflict=q.conflict.eq("Y").sum(),
                        surprise=q.surprise.ne("X").sum(),market=q.scope.eq("M").sum(),
                        review=q.review_flag.sum(),market_review=(q.scope.eq("M")&q.review_flag).sum(),
                        surprise_review=(q.surprise.ne("X")&q.review_flag).sum()))
    cues=[]
    for subset,q in [("all",base),("uniform",base[base.stratum=="uniform"]),("evaluation",base[base.split=="evaluation"])]:
        for cue,label,actual in [("headline_cue","market_review",q.scope.eq("M") & q.review_flag),
                           ("expectation_cue","surprise",q.surprise.ne("X")),
                           ("similarity_40","same_event",q.novelty.isin(["R","U"])),
                           ("similarity_40","repeat",q.novelty.eq("R"))]:
            tp=int((q[cue]&actual).sum())
            n=int(q[cue].sum())
            count=int(actual.sum())
            cues.append(dict(sample=subset,cue=cue,label=label,n=len(q),calls=n,tp=tp,positive=count,
                             precision=tp/n if n else None,recall=tp/count if count else None))
    counts=[]
    for field in FIELDS:
        for code in FIELDS[field]:
            counts.append(dict(field=field,code=code,**{s:int((z[field].eq(code)&z.split.eq(s)).sum())
                            for s in PERIODS},uniform=int((z[field].eq(code)&z.stratum.eq("uniform")).sum())))
    return dict(summary=pd.DataFrame(summary),cues=pd.DataFrame(cues),support=pd.DataFrame(counts))


def main():
    source=ROOT/"sample.json"
    for name,h in json.loads(source.read_bytes())["files"].items():
        if prior.digest(Path(name))!=h: raise ValueError("Changed source "+name)
    m=pd.read_csv(ROOT/"manifest.csv",keep_default_na=False)
    d=pd.read_parquet(LOCAL/"source.parquet").set_index("uid")
    verify_sample(m,d)
    cut=clusters(m,d)
    z,agreement_table=labels(m,d)
    z=z.merge(cut,on=["uid","split","context_id"],validate="1:1")
    z["assigned_central"]=[t in firms(f) if t else None for t,f in zip(z.assigned_stock,z.firms)]
    routes,attrib,inventory=route_check(z,d)
    reports=dict(labels=z,partition=cut,agreement=agreement_table,route_match=routes,attribution=attrib,
                 extra_mentions=inventory,paired=paired(routes,z),market=review_market(z,d),**tables(z,d))
    files=[source,LOCAL/"source.parquet",ROOT/"PLAN.md",ROOT/"PROTOCOL.md",ROOT/"decisions.psv",
           ROOT/"a.psv",ROOT/"b.psv",ROUTE/"articles.parquet",ROUTE/"assignments.parquet",
           ROOT/"market_review.psv",cov.old.SOURCE,Path("scripts/news5_reference.py"),Path("scripts/news5_decisions.py")]
    for name,table in reports.items():
        files.append(ROOT/(name+".csv"))
        csv(files[-1],table)
    common.atomic_json(ROOT/"audit.json",dict(decisions=len(z),replicated=int(z.replicate.sum()),
                      adjudicated=int(z.adjudicated.sum()),human_verified=False,
                      files={p.as_posix():prior.digest(p) for p in files}))
    print(agreement_table.round(3).to_string(index=False))
    print(reports["summary"].query("split=='all'").to_string(index=False))
    print(attrib.query("input=='identical' and subset=='all'").round(3).to_string(index=False))


if __name__=="__main__":
    main()
