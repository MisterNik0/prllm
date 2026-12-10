"""Record a student's own verdict, evidence, explanation and measured review time."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import paper_for
from src.validation import ROOT, VERDICTS, index_unique, json_line, read_jsonl, validate, validate_eids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = ROOT / "data/submission"
    parser.add_argument("--student", required=True)
    parser.add_argument("--method", choices=("manual", "llm_corrected", "agent_corrected"), default="manual")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--data-dir", type=Path, default=default_dir)
    args = parser.parse_args()
    rows = read_jsonl(args.data_dir / "inputs.jsonl", "input")
    rows = [row for row in rows if row["instance_id"].startswith(args.prefix)]
    if not rows:
        raise ValueError("No matching claims")
    path = args.data_dir / f"{args.method}.jsonl"
    existing = index_unique(read_jsonl(path, "annotation")) if path.exists() else {}
    raw = {}
    if args.method != "manual":
        raw_path = args.data_dir / (args.method.removesuffix("_corrected") + "_raw.jsonl")
        raw = index_unique(read_jsonl(raw_path, "prediction"))
    for row in rows:
        iid = row["instance_id"]
        if iid in existing:
            continue
        article = paper_for(row)
        print(f"\n{iid} | {row['claim']['source_location']}\n{row['claim']['text']}")
        print(f"Структурированная статья — {row['article_path']}")
        original = raw.get(iid)
        if args.method != "manual":
            if not original:
                print("У модели нет успешного ответа. Технический отказ фиксируется в журнале.")
                continue
            print(f"Сырой ответ — {original['verdict']}, {original['predicted_eids']}")
            print(original["rationale_short"])

        while True:
            verdict = input(f"Вердикт ({'/'.join(VERDICTS)}, Enter — пропустить): ").strip()
            if not verdict:
                break
            bids = input("ID блоков через пробел (Enter — пустой список): ").split()
            rationale = input("Обоснование своими словами: ").strip()
            if original and not rationale:
                rationale = original["rationale_short"]
            timestr = input("Фактическое время в минутах по таймеру: ").strip().replace(",", ".")
            changes = []
            if original:
                if original["verdict"] != verdict:
                    changes.append(f"verdict: {original['verdict']} -> {verdict}")
                if original["predicted_eids"] != bids:
                    changes.append(f"supporting_eids: {original['predicted_eids']} -> {bids}")
                if original["rationale_short"] != rationale:
                    changes.append("rationale: revised after checking the source")
            try:
                minutes = float(timestr)
                if not 0 <= minutes < float("inf"):
                    raise ValueError("Time must be finite and nonnegative")
                annotation = dict(instance_id=iid, method=args.method, verdict=verdict,
                                  supporting_eids=bids, rationale=rationale, annotator_id=args.student,
                                  reviewer_id=args.student if original else None, changes_from_raw=changes,
                                  review_status="resolved" if original else "draft", human_minutes=minutes)
                validate("annotation", annotation)
                validate_eids(annotation, article["blocks"])
            except ValueError as error:
                print(f"Проверь поля — {error}")
                continue
            with path.open("a", encoding="utf-8") as file:
                file.write(json_line(annotation))
            print(f"Запись {iid} сохранена")
            break


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError) as error:
        raise SystemExit(str(error) or "Работа завершена. Введённые записи сохранены.") from error
