"""Compare the recoverable pre-cutoff story with later publisher versions. No forecast inputs."""
import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import re
from urllib.parse import urlencode

import pandas as pd

from scripts import news5i_snapshots as archive
from scripts.news5i_pages import ROOT, Clocks, csv


class Body(HTMLParser):
    """Extract prose paragraphs from the publisher's identified article body."""
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.paragraphs = []
        self.current = None

    def handle_starttag(self,tag,attrs):
        if tag == "div":
            if self.depth:
                self.depth += 1
            elif dict(attrs).get("id") == "article-body":
                self.depth = 1
        if self.depth and tag == "p":
            self.current = []

    def handle_data(self,data):
        if self.current is not None:
            self.current.append(data)

    def handle_endtag(self,tag):
        if tag == "p" and self.current is not None:
            line = re.sub(r"\s+"," ","".join(self.current)).strip()
            if line:
                self.paragraphs.append(line)
            self.current = None
        if self.depth and tag == "div":
            self.depth -= 1


def summary(response, name, when, original):
    data = response["text"]
    stamps = Clocks()
    stamps.feed(data)
    body = Body()
    body.feed(data)
    rows = body.paragraphs
    if not rows:
        raise ValueError("Publisher body absent")
    first = original or rows
    result = dict(version=name,observed=when,
            published=" ".join(sorted(stamps.values.get("published",[]))),
            modified=" ".join(sorted(stamps.values.get("modified",[]))),
            paragraphs=len(rows),matched=sum((Counter(first)&Counter(rows)).values()),
            prose_sha256=hashlib.sha256("\n".join(rows).encode()).hexdigest())
    return rows, result


def main(online=False):
    url = "https://www.fool.com/investing/2026/01/20/i-predicted-ai-stocks-would-power-stock-market-gai/"
    archive_url = "https://web.archive.org/web/"
    before = archive_url+"20260120135422id_/"+url
    version = archive.fetch(before,False)
    stamp = pd.Timestamp("2026-01-20 13:54:22",tz="UTC")
    if version.get("url") != before or pd.Timestamp(version["memento"]) != stamp:
        raise ValueError("Unexpected replay")
    original, initial = summary(version,"pre_cutoff",stamp,None)
    report = [initial]
    index = archive.fetch("https://archive.org/wayback/available?"+urlencode(
        {"url":url,"timestamp":"20260121140000"}),online)
    if index["status"] == "200":
        closest = archive.json.loads(index["text"]).get("archived_snapshots",{}).get("closest",{})
        key = closest.get("timestamp")
        if key and "20260120184918" < key < "20260701000000":
            when = pd.to_datetime(key,format=archive.FMT,utc=True)
            replay = archive_url+key+"id_/"+url
            response = archive.fetch(replay,online)
            if response.get("url")==replay and pd.to_datetime(response.get("memento"),utc=True,errors="coerce")==when:
                report.append(summary(response,"later_capture",when,original)[1])
    current = archive.fetch(url+"?source=iedfolrf0000001",online)
    if current["status"] == "200":
        report.append(summary(current,"publisher_lookup","offline_review",original)[1])
    csv(ROOT/"versions.csv",report)
    print(pd.DataFrame(report).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--online",action="store_true")
    main(ap.parse_args().online)
