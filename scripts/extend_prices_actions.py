"""Retrieve daily close, adjusted close and event histories for overnight transformations."""
from datetime import datetime
import json
import time
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from urllib.error import HTTPError

import pandas as pd

from scripts.extend_prices_fetch import DATA,NAMES,ET

ACTIONS=DATA/"actions"


def chart(symbol,host):
    url=f"https://{host}.finance.yahoo.com/v8/finance/chart/{symbol}?"+urlencode(dict(
        period1=1355961600,period2=1454284800,interval="1d",events="div,splits"))
    with urlopen(Request(url,headers={"User-Agent":"Mozilla/5.0"}),timeout=25) as r:
        q=json.load(r)["chart"]["result"][0]
    if q["meta"]["symbol"]!=symbol or q["meta"]["currency"]!="USD":
        raise ValueError("Unexpected identifier")
    quote=q["indicators"]["quote"][0]
    price=pd.DataFrame(dict(date=pd.to_datetime(q["timestamp"],unit="s",utc=True).tz_convert(ET).strftime("%Y-%m-%d"),
        close=quote["close"],adjclose=q["indicators"]["adjclose"][0]["adjclose"],volume=quote["volume"]))
    if price.date.duplicated().any() or len(price)<756 or price.date.max()!="2016-01-29":
        raise ValueError("Incomplete or duplicated daily history")
    return dict(symbol=symbol,source=url,events=q.get("events",{}),rows=price.to_dict("records"))


def main():
    ACTIONS.mkdir(exist_ok=True,parents=True)
    for symbol in sorted(NAMES):
        dest=ACTIONS/(symbol+".json")
        if dest.exists():
            continue
        for i,host in enumerate(("query1","query2")):
            try:
                data=chart(symbol,host)
            except HTTPError as e:
                if e.code in (401,403,429) or i:
                    raise
                time.sleep(2)
                continue
            dest.write_text(json.dumps(data),encoding="utf-8")
            print(symbol,len(data["rows"]),data["events"].get("splits",{}),flush=True)
            break
        time.sleep(.25)


if __name__=="__main__":
    main()
