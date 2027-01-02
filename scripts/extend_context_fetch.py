"""Acquire the same market and calendar inputs as the v2 context build for 2013–15."""
from datetime import date
from pathlib import Path

from scripts import fetch_official_quant_data as official

OUT = Path("outputs/forecast_transfer/extension/context/official")
ROOT = Path("experiments/forecast_transfer/extension/context")
FIRST = date(2013,1,1)
LAST = date(2015,12,31)
MACRO = ("source","event_name","release_date","release_time_et","before_09_cutoff",
         "schedule_status","source_url")


def raw(path,url):
    if path.is_file():
        return path.read_bytes()
    data=official.fetch_bytes(url,timeout=35,retries=1)
    official.write_bytes_atomic(path,data)
    return data


def main():
    observations,calendar,log=[],[],[]
    for sid in official.FRED_SERIES:
        path=OUT/f"raw/{sid}.csv"
        rows,url,data=official.fetch_fred_series(sid,start=FIRST,end=LAST,fetcher=lambda link:raw(path,link))
        if len(rows)<750 or not all(str(FIRST)<=r["date"]<=str(LAST) for r in rows):
            raise ValueError(f"Unexpected observations for {sid}")
        observations.extend(rows)
        log.append(dict(name=sid,source=url,sha256=official.sha256_bytes(data),rows=len(rows)))
        print(sid,len(rows),flush=True)
    for y in range(FIRST.year,LAST.year+1):
        for name,template,parse in [("bls",official.BLS_YEAR_URL,official.parse_bls_calendar),
                                    ("fed",official.FOMC_HISTORICAL_URL,official.parse_fomc_headings)]:
            link=template.format(year=y)
            data=raw(OUT/f"raw/{name}{y}.html",link)
            rows=parse(data,y)
            print(y,name,len(rows),flush=True)
            for rec in rows:
                rec["source_url"]=link
                if not rec["release_date"].startswith(str(y)):
                    raise ValueError("Unexpected release year")
            if (name=="bls" and not 50<=len(rows)<=72) or (name=="fed" and len(rows)!=8):
                raise ValueError(f"Check {name} calendar {y}")
            calendar.extend(rows)
            log.append(dict(name=f"{name}{y}",source=link,sha256=official.sha256_bytes(data),rows=len(rows)))
    official.write_csv_atomic(OUT/"fred_market_series.csv",observations,("date","series_id","value"))
    official.write_csv_atomic(OUT/"macro_release_calendar.csv",sorted(calendar,key=lambda r:r["release_date"]),MACRO)
    official.write_json_atomic(ROOT/"sources.json",{"sources":log})


if __name__=="__main__":
    main()
