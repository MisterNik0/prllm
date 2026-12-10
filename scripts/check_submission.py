import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import paper_for
from src.validation import index_unique, read_jsonl, validate_eids

FILES = {
    "manual": "annotation", "llm_raw": "prediction", "llm_corrected": "annotation",
    "agent_raw": "prediction", "agent_corrected": "annotation", "reviews": "review",
    "final_annotations": "annotation",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--minimum", type=int, default=12)
    args = parser.parse_args()
    data = args.data_dir
    inputs = index_unique(read_jsonl(data / "inputs.jsonl", "input"))
    sources = index_unique(read_jsonl(data / "paper_sources.jsonl"), "paper_id")
    problems = []
    counts = Counter(row["paper_id"] for row in inputs.values())
    if len(inputs) < args.minimum or (args.minimum >= 12 and len(counts) < 2):
        problems.append(f"Team requires ≥{args.minimum} claims and distinct articles; found {dict(counts)}")
    for pid, count in counts.items():
        if pid not in sources:
            problems.append(f"{pid}: missing paper_sources record")
        if count < 6:
            problems.append(f"{pid}: only {count} claims")
    papers = {iid: paper_for(row)["blocks"] for iid, row in inputs.items()}
    records = {}
    for name, kind in FILES.items():
        path = data / f"{name}.jsonl"
        records[name] = index_unique(read_jsonl(path, kind)) if path.exists() else {}
        missing = inputs.keys() - records[name].keys()
        extras = records[name].keys() - inputs.keys()
        print(f"{name}: {len(inputs.keys() & records[name].keys())}/{len(inputs)}")
        if missing:
            problems.append(f"{name}: missing {', '.join(sorted(missing))}")
        if extras:
            problems.append(f"{name}: unknown {', '.join(sorted(extras))}")
        for iid in inputs.keys() & records[name].keys():
            row = records[name][iid]
            try:
                validate_eids(row, papers[iid])
            except ValueError as error:
                problems.append(f"{name}: {error}")
            if kind == "annotation":
                expected = "final" if name == "final_annotations" else name
                if row["method"] != expected:
                    problems.append(f"{name}/{iid}: incorrect method")

    ownership = {}
    for iid in inputs:
        manual = records["manual"].get(iid)
        review = records["reviews"].get(iid)
        final = records["final_annotations"].get(iid)
        if manual:
            owner = manual["annotator_id"]
            pid = inputs[iid]["paper_id"]
            owners = ownership.setdefault(pid, set())
            owners.add(owner)
            if manual["changes_from_raw"]:
                problems.append(f"{iid}: manual contains changes_from_raw")
            for name in ("llm", "agent"):
                raw = records[f"{name}_raw"].get(iid)
                corrected = records[f"{name}_corrected"].get(iid)
                if raw and corrected:
                    changed = (raw["verdict"] != corrected["verdict"]
                               or set(raw["predicted_eids"]) != set(corrected["supporting_eids"])
                               or raw["rationale_short"] != corrected["rationale"])
                    if changed and not corrected["changes_from_raw"]:
                        problems.append(f"{iid}: {name} corrections missing changes_from_raw")
        if review and (not review["source_checked"] or review["reviewer_id"] == review["author_id"]
                       or (manual and review["author_id"] != manual["annotator_id"])):
            problems.append(f"{iid}: review is not an independent source check")
        if final and (not review or final["reviewer_id"] != review["reviewer_id"]
                      or final["review_status"] not in {"agreed", "resolved"}
                      or (not review["agreed"] and final["review_status"] != "resolved")):
            problems.append(f"{iid}: final lacks an aligned, agreed or resolved review")
    for pid, owners in ownership.items():
        if len(owners) > 1:
            problems.append(f"{pid}: multiple claim owners for a single article")
    if problems:
        print("\n".join(problems), file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
