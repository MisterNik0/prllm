import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    "paper": "paper", "input": "claim_input", "prediction": "prediction",
    "annotation": "student_annotation", "review": "review",
}
VERDICTS = ("warranted", "overclaimed", "contradicted", "insufficient")


@lru_cache
def schema(kind):
    path = ROOT / "schemas" / f"{SCHEMAS[kind]}.schema.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate(kind, row):
    errors = sorted(Draft202012Validator(schema(kind)).iter_errors(row), key=lambda e: e.json_path)
    if errors:
        raise ValueError(f"{kind} {errors[0].json_path}: {errors[0].message}")
    if kind == "paper":
        index_unique(row["blocks"], "bid")
    if kind == "input" and not row["claim"]["text"].strip():
        raise ValueError("Empty claim")


def validate_eids(row, blocks):
    valid_ids = {block["bid"] for block in blocks}
    for field in ("predicted_eids", "supporting_eids", "suggested_eids"):
        unknown = set(row.get(field, [])) - valid_ids
        if unknown:
            raise ValueError(f"{row['instance_id']}: unknown {field} {sorted(unknown)}")
    if row.get("verdict") in VERDICTS[:3]:
        for field in ("predicted_eids", "supporting_eids"):
            if field in row and not row[field]:
                raise ValueError(f"{row['instance_id']}: {row['verdict']} requires evidence")


def index_unique(rows, field="instance_id"):
    index = {}
    for row in rows:
        key = row[field]
        if key in index:
            raise ValueError(f"Duplicate {field}: {key}")
        index[key] = row
    return index


def read_jsonl(path, kind=None):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected a JSON object")
                if kind:
                    validate(kind, row)
                rows.append(row)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    return rows


def json_line(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
