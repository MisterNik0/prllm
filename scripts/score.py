import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.validation import VERDICTS, index_unique, read_jsonl


def ratio(numerator, denominator):
    return {"n": numerator, "d": denominator, "value": numerator / denominator if denominator else None}


def score(gold, pred, ids):
    matrix = {label: dict.fromkeys(VERDICTS, 0) for label in VERDICTS}
    matched = returned = expected = 0
    for iid in ids:
        reference = gold[iid]
        result = pred[iid]
        matrix[reference["verdict"]][result["verdict"]] += 1
        true_ids = set(reference["supporting_eids"])
        predicted_ids = set(result["predicted_eids"])
        matched += len(true_ids & predicted_ids)
        expected += len(true_ids)
        returned += len(predicted_ids)
    f1 = {}
    for label in VERDICTS:
        tp = matrix[label][label]
        gold_count = sum(matrix[label].values())
        pred_count = sum(row[label] for row in matrix.values())
        if gold_count or pred_count:
            f1[label] = ratio(2 * tp, gold_count + pred_count)
    return {
        "verdict_accuracy": ratio(sum(matrix[label][label] for label in VERDICTS), len(ids)),
        "confusion_gold_by_prediction": matrix,
        "f1_by_observed_label": f1,
        "macro_f1_observed_labels": statistics.mean(row["value"] for row in f1.values()) if f1 else None,
        "evidence_micro_precision": ratio(matched, returned),
        "evidence_micro_recall": ratio(matched, expected),
    }


def correction_report(pred, corrected, ids):
    rows = sorted(ids & corrected.keys())
    minutes = [corrected[iid]["human_minutes"] for iid in rows]
    return {
        "coverage": ratio(len(rows), len(ids)),
        "verdict_changed": ratio(sum(pred[iid]["verdict"] != corrected[iid]["verdict"] for iid in rows), len(rows)),
        "evidence_set_changed": ratio(sum(set(pred[iid]["predicted_eids"]) != set(corrected[iid]["supporting_eids"])
                                          for iid in rows), len(rows)),
        "mean_minutes": statistics.mean(minutes) if minutes else None,
        "median_minutes": statistics.median(minutes) if minutes else None,
        "total_minutes": sum(minutes), "per_instance_minutes": dict(zip(rows, minutes)),
    }


def robustness_report(gold, base, variants, manifest):
    groups = defaultdict(list)
    seen = set()
    for entry in manifest:
        source = entry["source_instance_id"]
        variant = entry["variant_instance_id"]
        transform = entry["transformation"]
        if transform not in {"claim_paraphrase", "article_format"} or (source, transform) in seen:
            raise ValueError(f"Invalid or duplicate robustness transformation: {source}, {transform}")
        seen.add((source, transform))
        groups[transform].append(entry)

    report = {}
    for transform, entries in groups.items():
        cases = []
        for row in entries:
            iid, vid = row["source_instance_id"], row["variant_instance_id"]
            if not row["semantic_equivalence_checked"] or not row["checked_by"]:
                continue
            if iid not in gold or iid not in base or vid not in variants:
                continue
            original, changed = base[iid], variants[vid]
            verdict_equal = original["verdict"] == changed["verdict"]
            evidence_equal = set(original["predicted_eids"]) == set(changed["predicted_eids"])
            cases.append({
                "source": iid, "variant": vid, "same_verdict": verdict_equal, "same_evidence": evidence_equal,
                "original_correct": original["verdict"] == gold[iid]["verdict"],
                "variant_correct": changed["verdict"] == gold[iid]["verdict"],
                "original": original, "transformed": changed,
            })
        report[transform] = {
            "usable_pairs": ratio(len(cases), len(entries)),
            **{name: ratio(sum(row[name] for row in cases), len(cases)) for name in
               ("same_verdict", "same_evidence", "original_correct", "variant_correct")},
            "cases": cases,
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--corrected", type=Path)
    parser.add_argument("--compare-corrected", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--paper-id")
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if bool(args.variants) != bool(args.manifest):
        parser.error("--variants and --manifest must be used together")
    if args.paper_id and not args.inputs:
        parser.error("--paper-id requires --inputs")
    if args.compare_corrected and not args.compare:
        parser.error("--compare-corrected requires --compare")

    gold = index_unique(read_jsonl(args.gold, "annotation"))
    if any(row["method"] != "final" or row["review_status"] not in {"agreed", "resolved"} for row in gold.values()):
        raise ValueError("Gold file must contain only agreed or resolved final annotations")
    if args.paper_id:
        inputs = index_unique(read_jsonl(args.inputs, "input"))
        gold = {iid: row for iid, row in gold.items() if inputs[iid]["paper_id"] == args.paper_id}
    if not gold:
        raise ValueError("No agreed gold cases in selected set")
    predictions = index_unique(read_jsonl(args.pred, "prediction"))
    methods = [(args.pred, predictions, args.corrected)]
    if args.compare:
        methods.append((args.compare, index_unique(read_jsonl(args.compare, "prediction")), args.compare_corrected))
    paired = set(gold).intersection(*(pred.keys() for _, pred, _ in methods))
    result = {"gold_count": len(gold), "gold_distribution": dict(Counter(row["verdict"] for row in gold.values())),
              "paired_cases": sorted(paired), "methods": {}}
    for path, pred, corrected_path in methods:
        present = gold.keys() & pred.keys()
        metrics = score(gold, pred, paired)
        metrics.update(coverage=ratio(len(present), len(gold)), missing=sorted(gold.keys() - pred.keys()),
                       accuracy_missing_as_failure=ratio(sum(pred[iid]["verdict"] == gold[iid]["verdict"]
                                                             for iid in present), len(gold)))
        if corrected_path:
            corrected = index_unique(read_jsonl(corrected_path, "annotation"))
            metrics["human_review"] = correction_report(pred, corrected, paired)
        result["methods"][str(path)] = metrics
    if args.variants:
        variants = index_unique(read_jsonl(args.variants, "prediction"))
        manifest = index_unique(read_jsonl(args.manifest), "variant_instance_id")
        result["robustness"] = robustness_report(gold, predictions, variants, manifest.values())
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
