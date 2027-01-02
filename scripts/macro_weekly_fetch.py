"""Retrieve dated weekly consensus tables via the public First Trust economics archive."""
import csv
from datetime import date
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import html
import re
import time
from urllib.parse import quote
from urllib.request import urlopen

BASE="https://www.ftportfolios.com"
INDEX="https://www.ftportfolios.com/Retail/Commentary/CommentaryArchiveList.aspx?CommentaryCategoryCode=ECONOMIC_RESEARCH&CommentaryTypeCode=MMO"
FOLDER=Path("outputs/forecast_transfer/macro/weekly")
CAL=Path("data/external/official-quant/macro_release_calendar.csv")


def index(fetch=False):
    path=FOLDER/"full.html"
    if fetch and not path.exists():
        with urlopen(INDEX,timeout=35) as f:
            path.write_bytes(f.read())
    metadata=path.read_text("utf-8")
    posts={}
    for y,m,day,slug in re.findall(r'href="/Commentary/EconomicResearch/(\d{4})/(\d+)/(\d+)/([^"]+)"',metadata,re.I):
        when=date(int(y),int(m),int(day))
        if date(2022,1,1)<=when<date(2026,7,1):
            posts[when]=BASE+f"/Commentary/EconomicResearch/{y}/{m}/{day}/"+quote(html.unescape(slug),safe="%-_.")
    if len(posts)<200:
        raise ValueError("Incomplete pre-release weekly index")
    return posts


def targets():
    with CAL.open(encoding="utf-8-sig") as f:
        days={date.fromisoformat(r["release_date"]) for r in csv.DictReader(f)
              if r["event_name"].startswith(("Consumer Price Index for ","Employment Situation for ","Producer Price Index for "))
              and "2022-01-01"<=r["release_date"]<="2026-06-30"}
    return sorted(days)


def relevant(posts):
    return {dt:url for dt,url in posts.items() if any(0<(day-dt).days<=5 for day in targets())}


def download(item):
    dt,url=item
    dest=FOLDER/f"{dt}.pdf"
    if dest.exists(): return True
    for attempt in range(2):
        try:
            with urlopen(url, timeout=28) as f:
                raw=f.read()
            if not raw.startswith(b"%PDF-"):
                print("Non-PDF",dt,flush=True)
                return False
            dest.write_bytes(raw)
            time.sleep(.35)
            return True
        except OSError as e:
            if getattr(e,"code",None) in (401,403,429): raise
            if not attempt: time.sleep(1.)
            else: print(dt,e,flush=True)
    return False


def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    chosen=relevant(index(True))
    print("Reports",len(chosen),"events",len(targets()),flush=True)
    with ThreadPoolExecutor(4) as executor:
        results=list(executor.map(download,sorted(chosen.items())))
    print(sum(results),"weekly reports downloaded")


if __name__=="__main__":
    main()
