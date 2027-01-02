"""Independent 3A/3B audit of First Trust PDFs, standardized surprises and availability.
Only the archived releases, official calendars, raw features and generated results are read.
"""
import calendar
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree
import numpy as np
import pandas as pd

OUT=Path("outputs/forecast_transfer/macro")
M=Path("experiments/forecast_transfer/macro")
W=OUT/"weekly"
A=M/"input_audit"
D="forecast_date"
KEYS=["release_date","indicator","period"]
ET="America/New_York"
CALENDAR=Path("data/prices/alpaca/calendar/2016-01-01_2026-06-30.json")
MARKET=OUT.parent/"shocks/features/market.parquet"
DIRECT={"nfp":"jobs","unemployment":"jobs","cpi":"cpi","core_cpi":"cpi","ppi":"ppi","core_ppi":"ppi"}
FILES={}


def checked(path):
    FILES[path.as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def assert_equal(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=0,equal_nan=True)


def page(record):
    """Extract column values by physical word coordinates instead of line character offsets."""
    path=W/(record.published+".pdf")
    data=path.read_bytes()
    digest=hashlib.sha256(data).hexdigest()
    assert digest==record.digest,path
    def read(command,*args):
        return subprocess.check_output([command,*args],stderr=subprocess.DEVNULL)
    fields=read("pdfinfo","-isodates",str(path)).decode().splitlines()
    clocks=[pd.Timestamp(k.split(":",1)[1].strip()) for k in fields if k.startswith(("CreationDate:","ModDate:"))]
    assert all(z.tzinfo is not None for z in clocks) and len(clocks)==2,path
    revise=max(clocks).tz_convert(ET)
    assert revise==pd.Timestamp(record.modified),path
    xml=ElementTree.fromstring(read("pdftotext","-bbox","-enc","UTF-8",str(path),"-"))
    pages=[[((float(k.attrib["xMin"])+float(k.attrib["xMax"]))/2,float(k.attrib["yMin"]),k.text)
           for k in p.iter() if k.tag.endswith("word")] for p in xml.iter() if p.tag.endswith("page")]
    words=pages[0]
    row_y=next(y for x,y,t in words if x>500 and y<125 and re.fullmatch("20[0-9]{2}",t))
    header=" ".join(word for x,y,word in sorted(words) if x>480 and abs(y-row_y)<1.2)
    printed=datetime.strptime(header.replace(",",""),"%B %d %Y").date()
    assert printed.isoformat()==record.published,(path,header)
    words=next(page for page in pages if any(t=="Consensus" and x>230 for x,y,t in page))
    assert any("Bloomberg" in t for x,y,t in words),path
    head=[(x,y) for x,y,t in words if t=="Consensus" and x>230]
    assert len(head)==1,path
    mid,top=head[0]
    days=[(y,re.split(r"[-/]",t)) for x,y,t in words if x<88 and y>top and re.fullmatch(r"\d+[-/]\d+",t)]
    rows=[]
    for x,y,t in words:
        if not (y>top and t=="7:30" and x<145): continue
        row=sorted((a,w) for a,b,w in words if abs(b-y)<2.75)
        label=" ".join(w for a,w in row if 125<a<mid-31)
        clean=re.sub(r"[^a-z]+","",label.lower())
        match=re.fullmatch(r"(cpi|ppi|nonfarmpayrolls|unemploymentrate|corecpi|coreppi)c?([a-z]{3,})",clean)
        if not match: continue
        month=next((n for n in range(1,13) if clean.endswith(calendar.month_abbr[n].lower()) or
                    clean.endswith(calendar.month_name[n].lower()) or n==9 and clean.endswith("sept")),None)
        assert month is not None,(path,label)
        key={"nonfarmpayrolls":"nfp","unemploymentrate":"unemployment","coreppi":"core_ppi",
             "corecpi":"core_cpi"}.get(match[1],match[1])
        stamp=max((z,v) for z,v in days if z<=y+2.75)[1]
        m,d=map(int,stamp)
        release=printed.replace(month=m,day=d,year=printed.year+(printed.month==12 and m==1))
        reference=f"{release.year-int(month>m):04d}-{month:02d}"
        cells="".join(w for a,w in row if abs(a-mid)<23)
        clock=next((w for a,w in row if w.lower() in ("am","pm")),"")
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?[K%]",cells): continue
        assert cells.endswith("K" if key=="nfp" else "%"),(path,label,cells)
        assert not [w for a,w in row if mid+116<a<mid+168],(path,label,"actual cell filled")
        rows.append(dict(published=record.published,release_date=str(release),period=reference,indicator=key,
                         clock=clock,price=float(cells[:-1]),document_date=str(revise.date()),
                         timely=revise.date()<release and 1<=(release-printed).days<=5,
                         pdf_date=revise.isoformat(),url=record.url))
    return rows,path,digest


def weekly():
    index=pd.read_csv(checked(M/"weekly/index.csv"))
    survey=pd.read_csv(checked(M/"weekly/survey.csv"))
    calendar_data=pd.read_csv(checked(M/"calendar/verification.csv")).query("indicator!='fed'")
    bls=pd.read_csv(checked(M/"bls/prints.csv"))
    assert len(bls)==len(survey)==len(calendar_data)==316
    a=bls.merge(calendar_data,on=KEYS+["release_time_et"],validate="1:1",suffixes=("","_calendar"))
    assert len(a)==316 and a.release_time_et.eq("08:30").all()
    for col in ["actual_calendar","actual_official","ff_actual"]:
        assert_equal(a.actual,a[col])
    with ThreadPoolExecutor(5) as pool:
        pdfs=list(pool.map(page,index.itertuples()))
    for _,path,digest in pdfs:
        FILES[path.as_posix()]=digest
    df=pd.DataFrame([r for rows,_,_ in pdfs for r in rows])
    subset=df.query("timely and clock=='am'")
    compare=survey.merge(subset,on=KEYS,how="left",validate="1:1",suffixes=("","_check"))
    if not np.allclose(compare.weekly,compare.price,equal_nan=True):
        print(compare.loc[compare.weekly.fillna(-999).ne(compare.price.fillna(-999)),KEYS+["weekly","price"]])
    assert_equal(compare.weekly,compare.price)
    keep=compare[compare.weekly.notna()]
    assert len(keep)==302
    for col in ["published","pdf_date","url"]:
        assert keep[col].eq(keep[col+"_check"]).all(),col
    df["outcome"]=np.select([~df.timely,df.clock.ne("am"),
                            ~pd.MultiIndex.from_frame(df[KEYS]).isin(pd.MultiIndex.from_frame(survey[KEYS]))],
                           ["late_metadata","pm","month_or_date"],"matched")
    df.sort_values(KEYS).to_csv(A/"reports.csv",index=False)
    print(df.outcome.value_counts().to_dict())
    a=a.merge(survey,on=KEYS,validate="1:1")
    assert len(a)==316
    a["lag"]=(pd.to_datetime(a.release_date)-pd.to_datetime(a.published)).dt.days
    a["agree"]=a.weekly.eq(a.forecast)
    a["agree_ff"]=a.weekly.eq(a.ff_forecast)
    a["gap"]=(a.weekly-a.forecast).abs()
    a["gap_ff"]=(a.weekly-a.ff_forecast).abs()
    tabs=[]
    for first in ["2022-01-01","2024-07-01"]:
        q=a[a.release_date.ge(first)]
        tab=q.groupby("indicator").agg(total=("indicator","size"),weekly=("weekly","count"),same_investing=("agree","sum"),
                     same_forex=("agree_ff","sum"),mae_investing=("gap","mean"),mae_forex=("gap_ff","mean"),
                     shortest_lead=("lag","min"),longest_lead=("lag","max"))
        tabs.append(tab.assign(first=first))
    pd.concat(tabs).reset_index().to_csv(A/"consensus.csv",index=False)
    return a,dict(pdfs=len(index),weekly=len(keep),matched_actuals=len(a),
                  lead_days=[int(a.lag.min()),int(a.lag.max())],outcomes=df.outcome.value_counts().to_dict())


def sequential(values):
    """Append each error to history only after assigning its own scale."""
    history=[]
    scale=[]
    output=[]
    for x in values:
        if pd.isna(x):
            scale.append(np.nan)
            output.append(np.nan)
            continue
        den=math.sqrt(sum(n*n for n in history)/len(history)) if len(history)>=6 else np.nan
        scale.append(den)
        output.append(max(-3,min(3,x/den)) if den>0 else np.nan)
        history=(history+[x])[-24:]
    return scale,output


def scalings(input_data):
    rows=pd.read_csv(checked(M/"inputs/prints.csv"))
    df=input_data.sort_values(KEYS).reset_index(drop=True)
    assert rows[KEYS].equals(df[KEYS])
    scores={}
    for indicator,q in df.groupby("indicator"):
        assert q.release_date.is_monotonic_increasing and q.release_date.is_unique
        for name,key in (("weekly","weekly"),("investing","forecast"),("forex","ff_forecast")):
            error=q.actual-q[key]
            scale,z=sequential(error)
            assert_equal(rows.loc[q.index,name+"_err"],error)
            assert_equal(rows.loc[q.index,name+"_rms"],scale)
            assert_equal(rows.loc[q.index,name+"_z"],z)
            for day,x in zip(q.release_date,z):
                scores[(name,day,indicator)]=x
    fed=pd.read_csv(checked(M/"fed/ledger.csv"))
    tests=pd.read_csv(checked(M/"inputs/fed.csv"))
    assert fed.release_date.is_unique and fed.release_date.is_monotonic_increasing
    assert tests.release_date.equals(fed.release_date)
    for name in ("path","mp1","statement"):
        scale,z=sequential(fed[name+"_bp"])
        assert_equal(tests[name+"_scale"],scale)
        assert_equal(tests[name+"_z"],z)
        for day,x in zip(fed.release_date,z):
            scores[(name,day,"fed")]=x
    rates=pd.read_csv(M/"calendar/verification.csv").query("indicator=='fed'").set_index("release_date")
    surprise=(rates.actual_official-rates.forecast)/.25
    assert_equal(tests.survey_z,tests.release_date.map(surprise))
    for day,x in surprise.items():
        scores[("survey_fed",day,"fed")]=x
    return scores,fed


def timed(fed):
    calendar_data=json.loads(checked(CALENDAR).read_bytes())
    dates=[s["date"] for s in calendar_data["sessions"] if "2022-11-01"<=s["date"]<="2026-06-30"]
    cutoff=[pd.Timestamp(day+" 09:00",tz=ET) for day in dates]
    assert len(dates)==917 and sorted(dates)==dates
    events=[]
    releases=pd.read_csv(checked(M/"bls/releases.csv"))
    for row in releases.itertuples():
        if row.release_date<dates[0]: continue
        name="jobs" if row.kind=="empsit" else row.kind
        events.append((name,row.release_date,pd.Timestamp(row.release_date+" "+row.release_time_et,tz=ET)))
    for row in fed.itertuples():
        if row.release_date<dates[0]: continue
        end=pd.Timestamp(row.window_end_et,tz=ET)
        assert end>=pd.Timestamp(row.release_et,tz=ET) and end.strftime("%Y-%m-%d")==row.release_date
        events.append(("fed",row.release_date,end))
    clocks=[]
    for name,day,ts in events:
        ready=ts+timedelta(minutes=15)
        k=next(i for i,d in enumerate(cutoff) if d>ready)
        assert k==0 or cutoff[k-1]<=ready
        clocks.append({"kind":name,"release_date":day,"eligible_et":ready.isoformat(),
                       D:dates[k],"lag_one":dates[k+1],"same_day":int(dates[k]==day)})
    expected=pd.DataFrame(clocks).sort_values(["release_date","kind"]).reset_index(drop=True)
    posted=pd.read_csv(checked(M/"inputs/events.csv")).sort_values(["release_date","kind"]).reset_index(drop=True)
    for name in ("release_date","kind",D):
        assert expected[name].equals(posted[name])
    assert_equal(expected.same_day,posted.same_day.astype(int))
    assert (expected.loc[expected.kind=="fed",D].to_list()==fed[fed.release_date>=dates[0]][D].to_list())
    expected.to_csv(A/"availability.csv",index=False)
    return dates,clocks


def daily_values(scores,dates,clocks):
    market=pd.read_parquet(checked(MARKET),columns=[D,"m_resp"])
    assert market[D].dt.strftime("%Y-%m-%d").to_list()==dates
    keys=("weekly","forex","investing","strict","survey_fed","statement","no_fed","lag_one")
    rows=[]
    for variant in keys:
        path=OUT/"daily.parquet" if variant=="weekly" else OUT/f"inputs/{variant}.parquet"
        daily=pd.read_parquet(checked(path))
        assert daily[D].dt.strftime("%Y-%m-%d").to_list()==dates
        base=variant if variant in ("forex","investing") else "weekly"
        pd_name=variant if variant in ("survey_fed","statement") else "path"
        result=pd.DataFrame(0.,index=dates,columns=daily.columns.drop(D))
        for item in clocks:
            origin=item["lag_one"] if variant=="lag_one" else item[D]
            kind,day=item["kind"],item["release_date"]
            if kind=="fed":
                z=[] if variant=="no_fed" else [scores[(pd_name,day,"fed")]]
            else:
                z=[scores.get((base,day,tag),np.nan)*(-1 if tag=="unemployment" else 1)
                   for tag,cl in DIRECT.items() if cl==kind]
                if origin==day: result.loc[origin,"same_day"]=1.
            z=[x for x in z if np.isfinite(x)]
            result.loc[origin,kind+"_day"]=1.
            result.loc[origin,"report"]=1.
            if not z or (variant=="strict" and kind!="fed" and len(z)!=2): continue
            result.loc[origin,"known"]=1.
            result.loc[origin,kind+"_known"]=1.
            result.loc[origin,kind+"_z"]=sum(z)/len(z)
            result.loc[origin,kind+"_abs"]=sum(abs(x) for x in z)/len(z)
        for k,x in zip(dates,market.m_resp):
            if result.at[k,"same_day"]:
                move=min(1.5,max(-1.5,x))
                result.at[k,"reaction"]=move
                result.at[k,"reaction_abs"]=abs(move)
                result.at[k,"confirm"]=-move*sum(result.at[k,col+"_z"] for col in ("jobs","ppi","cpi"))
                result.at[k,"amplify"]=abs(move)*sum(result.at[k,col+"_abs"] for col in ("jobs","ppi","cpi"))
        assert result.shape==(917,23)
        actual=daily.drop(columns=D).to_numpy()
        assert_equal(result.to_numpy(),actual)
        rows.append(dict(variant=variant,dates=len(dates),inputs=result.shape[1],reports=int(result.report.sum()),
                        with_surprises=int(result.known.sum()),max_error=np.abs(result.to_numpy()-actual).max()))
    pd.DataFrame(rows).to_csv(A/"daily_checks.csv",index=False)
    return rows


def main():
    A.mkdir(exist_ok=True,parents=True)
    inputs,summary=weekly()
    scores,fed=scalings(inputs)
    dates,clocks=timed(fed)
    daily=daily_values(scores,dates,clocks)
    for name in ("availability","daily_checks","consensus","reports"):
        checked(A/(name+".csv"))
    log=dict(**summary,events=len(clocks),fed=len(fed),
             daily_values=sum(x["dates"]*x["inputs"] for x in daily),files=FILES)
    (A/"verification.json").write_text(json.dumps(log,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in log.items() if k!="files"})


if __name__=="__main__":
    main()
