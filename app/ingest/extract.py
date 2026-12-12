"""MedlinePlus XML -> data/processed/docs.jsonl (one doc per English health topic in the chosen groups).

Each doc: {"doc_id", "source_url", "title", "also_called", "groups", "text"}
"text" is markdown-like: "### Heading", paragraphs, "- list items".
"""
from __future__ import annotations

import json
import pathlib
import re
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup

GROUPS = {"Blood, Heart and Circulation", "Diabetes Mellitus", "Metabolic Problems"}
OUT = pathlib.Path("data/processed/docs.jsonl")


def _clean(s: str) -> str:
    s = " ".join(s.split())
    return re.sub(r"\s+([,.;:!?)])", r"\1", s).replace("( ", "(")


def _own_text(el) -> str:
    """Text of an element, excluding nested lists (they are emitted as their own lines)."""
    parts = []
    for c in el.children:
        if getattr(c, "name", None) in ("ul", "ol"):
            continue
        parts.append(c.get_text(" ", strip=True) if hasattr(c, "get_text") else str(c).strip())
    return _clean(" ".join(p for p in parts if p))


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    lines: list[str] = []
    for el in soup.find_all(["h2", "h3", "h4", "p", "li"]):
        if el.name == "p" and el.find_parent("li"):
            continue  # the <li> already covers it
        if el.name == "li":
            txt = _own_text(el)
            depth = max(len(el.find_parents(["ul", "ol"])) - 1, 0)
            if txt:
                lines.append("  " * depth + f"- {txt}")
            continue
        txt = _clean(el.get_text(" ", strip=True))
        if not txt:
            continue
        lines.append(f"\n### {txt}" if el.name in ("h2", "h3", "h4") else txt)
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract(xml_path: str = "data/raw/mplus_topics.xml", groups: set[str] = GROUPS) -> list[dict]:
    root = ET.parse(xml_path).getroot()
    docs = []
    for t in root.findall("health-topic"):
        if t.get("language") != "English":
            continue
        tgroups = [g.text for g in t.findall("group")]
        if not set(tgroups) & groups:
            continue
        summary = t.findtext("full-summary") or ""
        text = html_to_text(summary)
        if len(text) < 200:
            continue
        docs.append({
            "doc_id": t.get("id"),
            "source_url": t.get("url"),
            "title": t.get("title"),
            "also_called": [a.text for a in t.findall("also-called") if a.text],
            "groups": tgroups,
            "text": text,
        })
    docs.sort(key=lambda d: d["title"].lower())
    return docs


def main():
    docs = extract()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    lens = [len(d["text"]) for d in docs]
    print(f"{len(docs)} docs -> {OUT}  chars: mean={sum(lens)//len(lens)} min={min(lens)} max={max(lens)}")


if __name__ == "__main__":
    main()
