import json
from functools import lru_cache
from pathlib import Path

from src.validation import ROOT, validate


@lru_cache
def load_paper(path):
    paper = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate("paper", paper)
    return paper


def paper_for(row):
    path = (ROOT / row["article_path"]).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("article_path must resolve inside the project")
    paper = load_paper(path)
    if paper["paper_id"] != row["paper_id"]:
        raise ValueError(f"{row['instance_id']}: mismatched paper_id")
    return paper
