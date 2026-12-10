"""Convert the fixed arXiv HTML edition to the course paper schema."""
import argparse
import json
import re
from pathlib import Path
from urllib.request import urlopen

from bs4 import BeautifulSoup

URL = "https://arxiv.org/html/2506.16791v4"
TITLE = "TabArena: A Living Benchmark for Machine Learning on Tabular Data"
AUTHORS = ["Nick Erickson", "Lennart Purucker", "Andrej Tschalzev", "David Holzmüller",
           "Prateek Mutalik Desai", "David Salinas", "Frank Hutter"]
PAPER = "TABARENA_V4"


def plain(node):
    return re.sub(r"\s+", " ", node.get_text()).strip()


def convert(source):
    soup = BeautifulSoup(source, "html.parser")
    article = soup.select_one("article.ltx_document")
    if article is None:
        raise ValueError("arXiv article body missing from input HTML")
    for node in article.select("math, img"):
        node.replace_with(node.get("alttext") or node.get("alt") or "")
    blocks = []
    section = "Front matter"
    for node in article.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "table",
                                  "figcaption", "caption", "div", "li"]):
        kind = "text"
        if node.name == "li" and "ltx_bibitem" not in node.get("class", []):
            continue
        if node.name == "div" and not set(node.get("class", [])) & {"ltx_p", "ltx_equation", "ltx_equationgroup"}:
            continue
        if any("ltx_bibitem" in x.get("class", []) for x in node.parents):
            continue
        if node.find_parent(["table", "figcaption", "caption"]) or node.find_parent(class_="ltx_equationgroup"):
            continue
        if node.name in ("div", "p") and node.find(["p", "table", "div"], class_="ltx_p"):
            continue
        if node.name.startswith("h"):
            section = plain(node)
            kind = "heading"
        if node.name in ("figcaption", "caption"):
            kind = "caption"
        if node.name == "table":
            rows = []
            for row in node.find_all("tr"):
                if row.find_parent("table") is not node:
                    continue
                cells = row.find_all(["td", "th"], recursive=False)
                # Retain row and column boundaries, including empty cells.
                rows.append(" | ".join(plain(cell) for cell in cells))
            value = "\n".join(rows).strip()
            kind = "table"
        else:
            value = plain(node)
        if not value:
            continue
        anchor = node.get("id") or next((p["id"] for p in node.parents if p.get("id")), "")
        entry = {"bid": f"b{len(blocks)+1:04d}", "kind": kind, "section": section, "text": value}
        if anchor:
            entry["label"] = "#" + anchor
        blocks.append(entry)
    if len(blocks) < 400 or sum(b["kind"] == "table" for b in blocks) < 10:
        raise ValueError("Incomplete article extraction")
    return {"paper_id": PAPER, "title": TITLE,
            "source": {"url": URL, "doi": "10.48550/arXiv.2506.16791", "authors": AUTHORS, "year": 2025},
            "blocks": blocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="Local copy of the exact source HTML")
    parser.add_argument("--output", type=Path, default=Path("data/papers/TABARENA_V4.json"))
    args = parser.parse_args()
    if args.html:
        html = args.html.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            html = response.read()
    paper = convert(html)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(paper['blocks'])} blocks, {sum(b['kind'] == 'table' for b in paper['blocks'])} tables")


if __name__ == "__main__":
    main()
