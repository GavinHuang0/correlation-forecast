"""Bounded check of historical capture evidence for 5G article URLs. No forecast labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import gzip
import hashlib
import html
import re
import json
import time
import urllib.request
import urllib.error
from urllib.parse import urlsplit, urlencode
import pandas as pd

REPORT = Path('experiments/forecast_transfer/news/timing/snapshots')
CACHE = Path('outputs/forecast_transfer/news/timing/snapshots')
DATA = Path('outputs/forecast_transfer/news')
NORMAL = Path('data/features/news_deterministic/massive_v1/normalized_articles.csv.gz')
HOSTS = ['www.fool.com', 'www.benzinga.com', 'www.globenewswire.com', 'www.investing.com']
FMT = '%Y%m%d%H%M%S'


def fetch(url, online):
    path = CACHE / (hashlib.sha256(url.encode()).hexdigest() + '.json')
    if path.exists():
        return json.loads(path.read_bytes())
    if not online:
        raise RuntimeError("Missing local response")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'historical-capture-study/1.0'})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read(4_000_001)
            if len(raw) > 4_000_000:
                raise ValueError('file too large')
            if raw.startswith(b'\x1f\x8b'):
                raw = gzip.decompress(raw)
            data = {'status': str(resp.status), 'text': raw.decode('utf8', errors='replace'),
                    'url':resp.geturl(), 'memento':resp.headers.get('Memento-Datetime','')}
    except urllib.error.HTTPError as exc:
        data = {'status': str(exc.code), 'text': exc.read(1024).decode('utf8',errors='replace')}
    except (ValueError, OSError) as exc:
        data = {'status': type(exc).__name__, 'text': ''}
        print(type(exc).__name__, str(exc)[:100], flush=True)
    path.write_text(json.dumps(data),encoding="utf8")
    return data


def base_url(u):
    parsed = urlsplit(u)
    if parsed.scheme != 'https' or parsed.netloc not in HOSTS or not parsed.path.startswith('/'):
        raise ValueError("URL outside the public study domains")
    return parsed._replace(query='', fragment='').geturl()


def universe():
    a = pd.read_parquet(DATA/'routing/articles.parquet', columns=[
        'primary_first','extract_id','article_id','publication','cutoff','forecast_date','headline','description'])
    excluded = pd.read_parquet(DATA/'forecast/exclude.parquet')
    a = a[a.primary_first & ~a.extract_id.isin(excluded.extract_id)]
    b = pd.read_csv(NORMAL, usecols=['provider_article_id','article_url'])
    x = a.merge(b,left_on='article_id',right_on='provider_article_id',validate='1:1')
    if len(x)!=17602 or (x.publication >= x.cutoff).any():
        raise ValueError("Unexpected input")
    x['host'] = x.article_url.map(lambda u:urlsplit(u).netloc)
    x['half'] = x.forecast_date.dt.strftime('%Y') + x.forecast_date.dt.month.le(6).map({True:'H1',False:'H2'})
    return x


def sample(x, collections):
    x = x[x.host.isin(HOSTS)].copy()
    x['overlap'] = 0.
    x['crawl'] = ''
    for record in collections:
        a,b = [pd.Timestamp(record[k],tz='UTC') for k in ['from','to']]
        use = (x.publication < b) & (x.cutoff > a)
        start = x.publication.clip(lower=a)
        end = x.cutoff.clip(upper=b)
        lead = (end-start).dt.total_seconds()
        take = use & lead.gt(x.overlap)
        x.loc[take,'overlap'] = lead[take]
        x.loc[take,'crawl'] = record['id']
    x['eligible'] = x.overlap > 0
    x.groupby(['host','half']).agg(excerpts=('eligible','size'),overlap=('eligible','sum')).to_csv(
        REPORT/'windows.csv',lineterminator='\n')
    chosen = x[x.eligible].sort_values(['overlap','article_id'],ascending=[False,True]).drop_duplicates(['host','half'])
    return chosen.sort_values(['half','host'])


def review(kind, item, online):
    url = base_url(item.article_url)
    if kind=='cc':
        query = 'https://index.commoncrawl.org/'+item.crawl+'-index?'+urlencode({'url':url,'output':'json'})
    elif kind=='wayback':
        query = 'https://archive.org/wayback/available?'+urlencode({
            'url':url,'timestamp':(item.cutoff-pd.Timedelta(seconds=1)).strftime(FMT)})
    else:
        raise ValueError(kind)
    data = fetch(query,online)
    result = data['status']
    stamps = []
    try:
        if kind=='cc':
            if result=='404' and 'No Captures' in data['text']:
                result='no_capture'
            if result=='200':
                hits = [json.loads(row) for row in data['text'].splitlines() if row.strip()]
                stamps = [h['timestamp'] for h in hits if str(h.get('status'))=='200']
                result='ok' if stamps else 'no_http200'
        elif result=='200':
            doc=json.loads(data['text'])
            if doc.get('error'):
                result='api_error'
            else:
                near=doc['archived_snapshots'].get('closest',{})
                if near.get('available') and str(near.get('status'))=='200':
                    stamps=[near['timestamp']]
                result='ok' if stamps else 'no_http200'
        dates = pd.to_datetime(stamps, format=FMT, utc=True)
    except (ValueError,KeyError,TypeError):
        result='unreadable'
        dates=pd.DatetimeIndex([],tz='UTC')
    valid = dates[(dates>=item.publication)&(dates<item.cutoff)]
    return dict(host=item.host,half=item.half,source=kind,crawl=item.crawl if kind=='cc' else '',
                url_sha256=hashlib.sha256(url.encode()).hexdigest(),published=item.publication,
                cutoff=item.cutoff,status=result,captures=len(dates),in_window=len(valid),
                earliest=min(dates) if len(dates) else '',latest=max(dates) if len(dates) else '')


def check(kind, chosen, online):
    rows=[]
    for item in chosen.itertuples():
        if online and rows:
            time.sleep(1.2)
        row=review(kind,item,online)
        rows.append(row)
        print(kind,item.host,item.half,row['status'],row['captures'],row['in_window'],flush=True)
    return rows


def gdelt(x, online):
    # Look at 90 minutes of public per-minute files from the busiest hour onward.
    start=x.publication.dt.floor('h').value_counts().idxmax()
    group=x[(x.publication>=start)&(x.publication<start+pd.Timedelta(hours=1))]
    def key(url):
        p=urlsplit(url)
        return p.netloc+p.path.rstrip('/')
    targets={key(row.article_url):row for row in group.itertuples()}
    def one(minute):
        file=minute.strftime(FMT)+'.gal.json.gz'
        data=fetch('https://data.gdeltproject.org/gdeltv3/gal/'+file,online)
        records=matches=in_window=0
        if data['status']=='200':
            try:
                for line in data['text'].splitlines():
                    doc=json.loads(line)
                    records+=1
                    row=targets.get(key(doc['url']))
                    if row:
                        matches+=1
                        in_window+=int(row.publication<=minute<row.cutoff)
            except (ValueError,KeyError,TypeError):
                data['status']='unreadable'
        print('gal',file,data['status'],records,matches,flush=True)
        return dict(minute=minute,status=data['status'],records=records,matches=matches,in_window=in_window)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,pd.date_range(start,periods=90,freq='min')))
    pd.DataFrame(rows).to_csv(REPORT/'gdelt.csv',index=False,lineterminator='\n')


def metadata(page, field):
    # Retain unambiguous, timezone-qualified dates only.
    values=set(re.findall(r'"'+field+r'"\s*:\s*"([^"]+)"',page))
    if len(values)!=1:
        return ''
    value=next(iter(values))
    if not re.search(r'(?:Z|[+-]\d\d:?\d\d)$',value):
        return ''
    date=pd.to_datetime(value,utc=True,errors='coerce')
    return '' if pd.isna(date) else date.isoformat()


def check_replay(item, when, online):
    url=base_url(item.article_url)
    stamp=when.strftime(FMT)
    query='https://web.archive.org/web/'+stamp+'id_/'+url
    d=fetch(query,online)
    status=d['status']
    exact=title=description=0
    digest=modified=published=''
    if status=='200':
        date=pd.to_datetime(d.get('memento',''),utc=True,errors='coerce')
        exact=int(date==when and d.get('url')==query)
        page=html.unescape(d['text'])
        clean=lambda s:re.sub(r'[\W_]+','',s.casefold())
        fields=re.findall(r'<title[^>]*>(.*?)</title>|"headline"\s*:\s*"([^"]+)"',page,flags=re.I|re.S)
        title=int(any(clean(item.headline) in clean(a+b) for a,b in fields))
        desc=clean(item.description)
        description=int(bool(desc) and desc in clean(page))
        modified=metadata(page,'dateModified')
        published=metadata(page,'datePublished')
        digest=hashlib.sha256(page.encode()).hexdigest()
    return dict(host=item.host,half=item.half,when=when,status=status,exact=exact,headline=title,
                description=description,datePublished=published,dateModified=modified,page_sha256=digest)


def replay(chosen, online, prefix=''):
    rows=[]
    for item in chosen.itertuples():
        row=review('wayback',item,False)
        if row['in_window']:
            if online and rows:
                time.sleep(1.5)
            result=check_replay(item,row['earliest'],online)
            print('Replay',item.host,item.half,result['status'],result['exact'],result['headline'],flush=True)
            rows.append(result)
    pd.DataFrame(rows,columns=['host','half','when','status','exact','headline','description',
                              'datePublished','dateModified','page_sha256']).to_csv(
        REPORT/(prefix+'replay.csv'),index=False,lineterminator='\n')


def random_group(x, chosen, near):
    pool=x[x.host.isin(HOSTS)&~x.article_id.isin(chosen.article_id)]
    if near:
        pool=pool[(pool.cutoff-pool.publication)<=pd.Timedelta(hours=2)]
    return pool.sort_values('article_id').groupby(['host','half']).sample(n=1, random_state=509).sort_values(['half','host'])


def main(online=False, stage='indexes'):
    CACHE.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    data=fetch('https://index.commoncrawl.org/collinfo.json',online)
    collections=[row for row in json.loads(data['text']) if row.get('from') and row.get('to')]
    x=universe()
    if stage=='gdelt':
        return gdelt(x,online)
    chosen=sample(x,collections)
    if len(chosen)!=16:
        raise ValueError('Incomplete coverage')
    if stage=='replay':
        return replay(chosen,online)
    if stage=='random':
        for near,prefix in ((True,'near_'),(False,'random_')):
            subset=random_group(x,chosen,near)
            rows=check('wayback',subset,online)
            pd.DataFrame(rows).to_csv(REPORT/(prefix+'queries.csv'),index=False,lineterminator='\n')
            replay(subset,online,prefix)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(check,k,chosen,online) for k in ['cc','wayback']]
        rows=[r for job in jobs for r in job.result()]
    pd.DataFrame(rows).to_csv(REPORT/'queries.csv',index=False,lineterminator='\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--online',action='store_true')
    parser.add_argument('--stage',choices=('indexes','gdelt','replay','random'),default='indexes')
    args=parser.parse_args()
    main(args.online,args.stage)
