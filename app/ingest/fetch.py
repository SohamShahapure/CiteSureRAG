"""Download the MedlinePlus health-topics XML once (cached in data/raw/).

Health-topic summaries are public domain (U.S. National Library of Medicine).
"""
from __future__ import annotations

import pathlib
import re
import sys

import httpx

RAW = pathlib.Path("data/raw")
INDEX_URL = "https://medlineplus.gov/xml.html"
UA = {"User-Agent": "citesure-portfolio-demo/0.1 (educational project)"}


def latest_xml_url() -> str:
    html = httpx.get(INDEX_URL, headers=UA, timeout=30, follow_redirects=True).text
    urls = re.findall(r'https://medlineplus\.gov/xml/mplus_topics_\d{4}-\d{2}-\d{2}\.xml', html)
    if not urls:
        raise RuntimeError("Could not find the health topics XML link on " + INDEX_URL)
    return sorted(set(urls))[-1]


def fetch(force: bool = False) -> pathlib.Path:
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / "mplus_topics.xml"
    if out.exists() and not force:
        print(f"cached: {out}")
        return out
    url = latest_xml_url()
    print(f"downloading {url}")
    with httpx.stream("GET", url, headers=UA, timeout=120, follow_redirects=True) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    (RAW / "SOURCE_URL.txt").write_text(url, encoding="utf-8")
    return out


if __name__ == "__main__":
    fetch(force="--force" in sys.argv)
