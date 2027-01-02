"""5F. Fetch the fixed news pilot with local Alpaca credentials and no order endpoints."""
import argparse
import gzip
import hashlib
import json
import time
import urllib.parse
import urllib.request
import urllib.error
from datetime import datetime, timezone, timedelta
from pathlib import Path

from scripts.fetch_alpaca_bars import AlpacaClient, load_credentials, DEFAULT_ENV_FILE

URL="https://data.alpaca.markets/v1beta1/news"
CACHE=Path("data/raw/alpaca_news/news5_pilot")
TARGETS=Path("config/news_target_universe_30.json")
WINDOWS={"2024-10":("2024-09-27","2024-10-14"),"2025-04":("2025-03-28","2025-04-14"),
         "2025-10":("2025-09-27","2025-10-14"),"2026-04":("2026-03-28","2026-04-15"),
         "2026-03":("2026-02-26","2026-03-06"),
         "2026-tail":("2026-04-24","2026-06-30")}
THIN=["EOG","UNP","GILD","WFC","QCOM"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def parameters(month):
    stocks=sorted(json.loads(TARGETS.read_bytes())["targets"])
    if len(stocks)!=30 or any(not s.isalpha() for s in stocks):
        raise ValueError("Unexpected universe")
    start,end=WINDOWS[month]
    # API orders by updated_at. A tail allows detection of edits after the last cut.
    tail=(datetime.fromisoformat(end)+timedelta(days=7)).date().isoformat()
    return dict(symbols=",".join(stocks),start=start+"T00:00:00Z",end=tail+"T23:59:59Z",
                sort="asc",include_content="false",exclude_contentless="false",limit=50)


def get(params,headers):
    req=urllib.request.Request(URL+"?"+urllib.parse.urlencode(params),headers=headers,method="GET")
    opener=urllib.request.build_opener(NoRedirect)
    for n in range(4):
        try:
            with opener.open(req,timeout=35) as r:
                result=json.loads(r.read())
            time.sleep(.42)
            if not isinstance(result.get("news"),list):
                raise RuntimeError("Unrecognized response")
            return result
        except urllib.error.HTTPError as e:
            if e.code in {429,500,502,503,504} and n<3:
                time.sleep(61 if e.code==429 else 2**n)
                continue
            raise RuntimeError(f"News unavailable. HTTP {e.code}") from None
        except (urllib.error.URLError,TimeoutError,json.JSONDecodeError) as e:
            if isinstance(e,urllib.error.URLError) and isinstance(e.reason,OSError) and "getaddrinfo" in str(e.reason):
                raise RuntimeError("Alpaca DNS unavailable") from None
            if n==3: raise RuntimeError("Alpaca connection failed") from None
            time.sleep(2**n)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(probe):
    headers=AlpacaClient(load_credentials(DEFAULT_ENV_FILE)).headers
    if probe:
        tests=[]
        for params in [dict(start="2015-01-01",end="2026-06-30",limit=1,sort="asc"),parameters("2026-tail")]:
            result=get(params,headers)
            article=result["news"][0] if result["news"] else {}
            tests.append(dict(request=params,first=article.get("updated_at"),created=article.get("created_at"),
                              source=article.get("source"),count=len(result["news"])))
            print(len(result["news"]),"articles, more?",bool(result.get("next_page_token")),
                  article.get("updated_at"),article.get("source"),sorted(article),flush=True)
        CACHE.mkdir(parents=True,exist_ok=True)
        (CACHE/"probe.json").write_bytes(json.dumps(tests,indent=2).encode())
        return
    for window in WINDOWS:
        directory=CACHE/window
        directory.mkdir(parents=True,exist_ok=True)
        done=directory/"complete.json"
        config=parameters(window)
        if done.exists():
            print(window,"already complete",flush=True)
            continue
        pages=[]
        tokens=set()
        total=0
        params=config.copy()
        for i in range(300):
            payload=get(params,headers)
            page=directory/f"{i:03d}.json.gz"
            keep=["id","headline","summary","created_at","updated_at","symbols","url","source"]
            rows=[{k:r.get(k) for k in keep} for r in payload["news"]]
            if i%10==0: print(window,i,"pages,",len(rows),"articles on page",flush=True)
            page.write_bytes(gzip.compress(json.dumps(rows,sort_keys=True).encode(),mtime=0))
            token=payload.get("next_page_token")
            pages.append(dict(filename=page.name,sha256=digest(page),rows=len(rows),has_next=bool(token)))
            total+=len(rows)
            if not token: break
            if token in tokens: raise ValueError("Pagination cycle")
            tokens.add(token)
            params["page_token"]=token
        else: raise ValueError("Pagination ceiling")
        print(window,len(pages),"pages",total,"articles",flush=True)
        info=dict(config=config,downloaded=datetime.now(timezone.utc).isoformat(),pages=pages,count=total)
        done.write_bytes(json.dumps(info,indent=2).encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--probe",action="store_true")
    collect(parser.parse_args().probe)
