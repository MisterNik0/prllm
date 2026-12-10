import argparse
import json
import textwrap
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import paper_for
from src.validation import ROOT, index_unique, json_line, read_jsonl

FOLDER = ROOT / "data/robustness"


def reformat_block(block):
    if block["kind"] == "table":
        # A table's line breaks separate rows even when there are no structured cells.
        return block["text"].replace(" | ", "   |   ")
    return textwrap.fill(" ".join(block["text"].split()), width=68,
                         break_long_words=False, break_on_hyphens=False)


def main():
    parser = argparse.ArgumentParser(description="Generate two draft variants per selected original")
    parser.add_argument("--input", type=Path, default=ROOT / "data/submission/inputs.jsonl")
    parser.add_argument("--paraphrases", type=Path, default=FOLDER / "paraphrases.json")
    parser.add_argument("--papers-only", action="store_true",
                        help="Rebuild local article copies without changing the saved inputs or manifest")
    args = parser.parse_args()
    originals = index_unique(read_jsonl(args.input, "input"))
    paraphrases = json.loads(args.paraphrases.read_text(encoding="utf-8-sig"))
    inputs = []
    manifest = []
    copies = {}
    manifest_path = FOLDER / "manifest.jsonl"
    previous = index_unique(read_jsonl(manifest_path), "variant_instance_id") if manifest_path.exists() else {}
    if not args.papers_only and any(entry["semantic_equivalence_checked"] for entry in previous.values()):
        raise ValueError("The manifest contains human reviews. Preserve it before rebuilding variants.")
    for iid, paraphrase in paraphrases.items():
        original = originals[iid]
        if not isinstance(paraphrase, str) or not paraphrase.strip() or paraphrase == original["claim"]["text"]:
            raise ValueError(f"{iid}: expected a distinct, nonempty paraphrase")
        paper_id = original["paper_id"]
        path = f"data/robustness/papers/{paper_id}_formatted.json"
        paper = paper_for(original)
        if path not in copies:
            copies[path] = {
                **paper, "blocks": [
                    {**block, "text": reformat_block(block)}
                    for block in paper["blocks"]
                ],
            }
        for transformation, variant in (
            ("claim_paraphrase", {**original, "claim": {**original["claim"], "text": paraphrase}}),
            ("article_format", {**original, "article_path": path}),
        ):
            variant_id = f"{iid}_{transformation}"
            inputs.append({**variant, "instance_id": variant_id})
            manifest.append(dict(source_instance_id=iid, variant_instance_id=variant_id,
                                 transformation=transformation, semantic_equivalence_checked=False,
                                 checked_by=None))

    for path, copy in copies.items():
        output = ROOT / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(copy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.papers_only:
        print(f"Rebuilt {len(copies)} local article copies")
        return
    (FOLDER / "inputs.jsonl").write_text("".join(map(json_line, inputs)), encoding="utf-8")
    manifest_path.write_text("".join(map(json_line, manifest)), encoding="utf-8")
    print(f"{len(paraphrases)} originals, {len(inputs)} variants awaiting human review")


if __name__ == "__main__":
    main()
