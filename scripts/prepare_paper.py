"""Build a reviewable full-text JSON draft from a text-based PDF."""
import argparse
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.validation import ROOT, validate

HEADING = re.compile(
    r"^(?:Abstract|Introduction|Methods|Results|Discussion|Conclusions?|References|"
    r"Appendix(?: [A-Z])?|\d+(?:\.\d+)*\s+[A-Z][^.!?]{1,90})$"
)
LABEL = re.compile(r"^(Figure|Fig\.|Table)\s+(\d+[A-Za-z]?)(?=\s|[:.])", re.I)


def draft_blocks(path):
    blocks = []
    empty_pages = []
    section = "Front matter"
    for page_number, page in enumerate(PdfReader(path).pages, 1):
        body = page.extract_text().strip()
        if not body:
            empty_pages.append(page_number)
            continue
        pending = []

        def append(kind, text, label=None):
            block = {
                "bid": f"b{len(blocks) + 1:04d}", "kind": kind, "section": section,
                "page": page_number, "text": text,
            }
            if label:
                block["label"] = label
            blocks.append(block)

        def flush():
            if not pending:
                return
            text = " ".join(pending)
            for part in textwrap.wrap(text, width=1200, break_long_words=False, break_on_hyphens=False):
                append("text", part)
            pending.clear()

        for raw in body.splitlines():
            line = " ".join(raw.split())
            if not line:
                flush()
            elif HEADING.fullmatch(line):
                flush()
                section = line
                append("heading", line)
            elif match := LABEL.match(line):
                flush()
                category = "Table" if match[1].casefold() == "table" else "Figure"
                append("caption", line, f"{category} {match[2]}")
            else:
                pending.append(line)
                if len(line) < 70 and line.endswith((".", "!", "?")):
                    flush()
        flush()

    if empty_pages:
        raise ValueError(f"No extractable text on pages {empty_pages}; transcribe or OCR those pages before use")
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--paper-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--source", required=True, help="URL of the source")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--author", action="append", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.paper_id):
        parser.error("--paper-id may contain letters, digits, underscores and hyphens")
    path = args.pdf.resolve()
    if not path.is_relative_to(ROOT):
        parser.error("Place the PDF inside this project, preferably in data/local/")
    output = ROOT / "data/papers" / f"{args.paper_id}.json"
    if output.exists():
        parser.error(f"Paper already exists: {output}")

    paper = {
        "paper_id": args.paper_id, "title": args.title,
        "source": {"url": args.source, "year": args.year, "authors": args.author},
        "blocks": draft_blocks(path),
    }
    validate("paper", paper)
    registry_path = ROOT / "data/pdf_sources.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8-sig")) if registry_path.exists() else {}
    with path.open("rb") as file:
        entry = {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.file_digest(file, "sha256").hexdigest()}
    if args.paper_id in registry and registry[args.paper_id] != entry:
        raise ValueError(f"PDF registry already has a different file for {args.paper_id}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(paper, ensure_ascii=False, indent=2) + "\n")
    if args.paper_id not in registry:
        registry[args.paper_id] = entry
        registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(paper['blocks'])} blocks → {output.relative_to(ROOT)}")
    print("Review reading order, captions and tables in the PDF before freezing the block IDs.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
