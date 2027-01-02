"""Match published, advance Bloomberg forecasts to dated BLS first prints."""
from datetime import date,datetime
from concurrent.futures import ThreadPoolExecutor
import re
import subprocess
import pandas as pd
from scripts.macro_weekly_fetch import FOLDER,index,relevant
from scripts.forecast_transfer import ROOT as DEST,common,csv

ROOT=DEST/"macro"
PRINTS=ROOT/"bls/prints.csv"
NAMES={"nonfarmpayrolls":"nfp","unemploymentrate":"unemployment","cpi":"cpi","corecpi":"core_cpi",
       "ppi":"ppi","coreppi":"core_ppi"}
KEYS=["release_date","indicator","period"]


def extract(text,dt):
    rows=[]
    head=next((x for x in text.splitlines() if "Consensus" in x and "Data" in x and "First Trust" in x),None)
    if not head or "Bloomberg" not in text: raise ValueError(str(dt))
    year=dt.year
    when=None
    for line in text.split(head,1)[1].splitlines():
        clock=re.search(r"^\s*(\d+)[-/](\d+)\s*/",line)
        if clock:
            month,day=map(int,clock.groups())
            when=date(year+int(dt.month==12 and month==1),month,day)
        if not when or not 0<(when-dt).days<=5: continue
        found=re.search(r"7:30\s*am\s+(.+?)\s+[-–—]\s*([A-Za-z]{3,})",line,re.I)
        if not found: continue
        kind=NAMES.get(re.sub("[^a-z]","",found[1].lower()))
        if not kind: continue
        m=datetime.strptime(found[2][:3],"%b").month
        period=f"{when.year-int(m>when.month):04}-{m:02}"
        # Reject a blank consensus field even when an in-house estimate is present.
        area=line[head.index("Consensus")-6:head.index("First Trust")-5]
        amount=re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)(K|%)\s*",area)
        if not amount or amount[2]!=("K" if kind=="nfp" else "%"): continue
        rows.append(dict(release_date=str(when),indicator=kind,period=period,weekly=float(amount[1])))
    return rows


def decode(task):
    dt,url=task
    path=FOLDER/f"{dt}.pdf"
    if not path.exists(): return [],dict(published=str(dt),url=url,reason="missing")
    meta=subprocess.check_output(["pdfinfo","-isodates",path],stderr=subprocess.DEVNULL).decode(errors="ignore")
    times=[pd.Timestamp(v) for v in re.findall(r"(?:CreationDate|ModDate):\s+(\S+)",meta)]
    if not times or any(not x.tz for x in times): raise ValueError((dt,times))
    latest=max(times).tz_convert("America/New_York")
    text=subprocess.check_output(["pdftotext","-layout","-enc","UTF-8",path,"-"],stderr=subprocess.DEVNULL).decode()
    obs=extract(text,dt)
    kept=[r for r in obs if latest.date()<date.fromisoformat(r["release_date"])]
    rows=[dict(**row,published=str(dt),pdf_date=latest.isoformat(),url=url) for row in kept]
    return rows,dict(published=str(dt),url=url,rows=len(rows),raw=len(obs),modified=latest.isoformat(),
                     digest=common.sha256_file(path))


def main():
    posts=relevant(index())
    with ThreadPoolExecutor(5) as ex:
        parsed=list(ex.map(decode,sorted(posts.items())))
    items=pd.DataFrame([row for block,_ in parsed for row in block])
    log=pd.DataFrame([x for _,x in parsed])
    if items.duplicated(KEYS).any(): raise ValueError("Multiple forecasts")
    ledger=pd.read_csv(PRINTS)[KEYS].merge(items,on=KEYS,how="left",validate="1:1")
    csv(ROOT/"weekly/index.csv",log)
    csv(ROOT/"weekly/survey.csv",ledger)
    print(len(posts),len(items),ledger.weekly.count(),log.loc[log.raw.ne(log.rows),"published"].tolist())
    print(ledger[ledger.weekly.isna()].groupby("indicator").release_date.agg(list).to_dict())


if __name__=="__main__":
    main()
