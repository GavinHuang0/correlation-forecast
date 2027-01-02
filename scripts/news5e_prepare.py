"""Build local unlabeled article, explicit company and current/earlier text examples."""
import json
import re
import pandas as pd

from scripts.news5_reference import LOCAL,ROOT,cov,prior,common

DEST=LOCAL.parent/"extractors"
REPORT=ROOT.parent/"extractors"
INPUT=LOCAL/"inputs.parquet"


def hits(text,t,aliases):
    # Use the same ticker and name boundaries as 5C. Count overlapping aliases just once.
    terms=[re.escape(s) for s in aliases[t]]
    match=r"(?i:"+"|".join(sorted(terms,key=len,reverse=True))+r")|\$"+t
    if len(t)>=3: match+="|"+t
    return list(re.finditer(r"(?<![A-Za-z0-9])(?:"+match+r")(?![A-Za-z0-9])",text))


def prepare(frame,targets,aliases):
    docs=[]
    for row in frame.itertuples():
        body=row.title+"\n"+row.excerpt
        docs.append(dict(key=row.uid,task="article",text=body))
        if row.prior_title:
            if not row.prior_published_at_utc < row.published:
                raise ValueError("Invalid context time")
            earlier=row.prior_title+"\n"+row.prior_excerpt
            docs.append(dict(key=row.uid,task="pair",text="Earlier report "+row.prior_published_at_utc+
                "\n"+earlier+"\nCurrent report "+row.published+"\n"+body))
        for target in targets:
            t=target.ticker
            span=hits(body,t,aliases)
            if bool(span)!=cov.has_name(body,t,aliases):
                raise ValueError("Candidate alias mismatch "+row.uid+" "+t)
            if not span: continue
            highlighted=body
            for s in reversed(span):
                highlighted=highlighted[:s.start()]+"["+s.group()+"]"+highlighted[s.end():]
            docs.append(dict(key=row.uid+"_"+t,task="firm",text="Company of interest is "+target.company+
                 " ("+t+"). Its mentions appear in brackets.\n"+highlighted,
                 headline=span[0].start()<len(row.title),position=span[0].start()/len(body),mentions=len(span)))
    return docs


def main():
    expected=json.loads((ROOT/"sample.json").read_bytes())["files"]
    for p in [INPUT,cov.TARGETS,cov.RULES]:
        if prior.digest(p)!=expected[p.as_posix()]: raise ValueError("Changed 5D input")
    frame=pd.read_parquet(INPUT)
    if len(frame)!=320 or frame.uid.duplicated().any():raise ValueError("Lost articles")
    names=cov.d2.load_targets(cov.TARGETS)
    aliases=cov.d2.build_aliases(names,cov.d2.load_static_rules(cov.RULES,names))
    docs=prepare(frame,names,aliases)
    common.atomic_text(DEST/"prompts.jsonl","".join(json.dumps(x,ensure_ascii=False)+"\n" for x in docs))
    print(pd.Series([d["task"] for d in docs]).value_counts())


if __name__=="__main__":
    main()
