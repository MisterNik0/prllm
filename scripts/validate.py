import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import load_paper, paper_for
from src.validation import SCHEMAS, index_unique, read_jsonl, validate_eids


def main():
    parser = argparse.ArgumentParser(description="Validate schema and article-local citations")
    parser.add_argument("--kind", choices=SCHEMAS, required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if args.kind == "paper":
        paper = load_paper(args.path.resolve())
        print(f"{paper['paper_id']}: {len(paper['blocks'])} valid blocks")
        return
    records = index_unique(read_jsonl(args.path, args.kind))
    if args.kind == "input":
        for row in records.values():
            paper_for(row)
    else:
        if not args.inputs:
            parser.error("--inputs is required for article-local citation validation")
        inputs = index_unique(read_jsonl(args.inputs, "input"))
        for iid, row in records.items():
            if iid not in inputs:
                raise ValueError(f"Unknown instance ID: {iid}")
            validate_eids(row, paper_for(inputs[iid])["blocks"])
    print(f"{args.path}: {len(records)} valid records")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
