"""Reconcile visual and textual observations without privileging either source."""

import json
import re
from decimal import Decimal

from jsonschema import Draft202012Validator

from src.vision import FIGURE

SMALL_COUNTS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
WORD_COUNTS = {word: value for value, word in enumerate(SMALL_COUNTS)}
COUNT = r"\d+|" + "|".join(WORD_COUNTS)
SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
CATEGORY_AXIS = re.compile(
    r"\bdistribution\s+of\s+[^.!?]+?\s+(?:across|among|by)\s+"
    r"([a-z][a-z -]*?)(?=\s+(?:in|for|under|on|with)\b|[.!?:,]|$)",
    re.IGNORECASE,
)
NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?!\w|\.\d)")
APPROXIMATE = re.compile(r"\b(?:about|around|roughly|approx\w*|estimat\w*)\b|[~≈]", re.IGNORECASE)
DIRECTIONS = (
    {"higher", "lower", "equal"},
    {"increases", "decreases", "unchanged"},
)
COMPARISON_FIELDS = (
    "kind", "quantity", "text_bid", "text_quote", "text_value", "visual_quote", "visual_value",
)
COMPARISON_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"enum": ["none", "category_count", "number", "direction"]},
        **{field: {"type": "string"} for field in COMPARISON_FIELDS[1:]},
    },
    "required": list(COMPARISON_FIELDS),
    "additionalProperties": False,
}


def parse_count(value):
    value = value.strip().casefold()
    if value.isascii() and value.isdecimal():
        return int(value)
    return WORD_COUNTS.get(value)


def category_comparison(claim, candidates, figure, visual):
    """Compare a full chart axis with prose explicitly describing that same figure."""
    axis = CATEGORY_AXIS.search(figure["text"])
    if visual["status"] != "readable" or not visual["visible_category_count"] or not axis:
        return None
    if re.search(r"\b(?:top|selected|subset|sample|examples?)\b", axis[1], re.IGNORECASE):
        return None
    category = axis[1].split()[-1].casefold()
    pattern = re.compile(
        rf"\b(?:across|among|spanning|spans?|covering|covers?)\s+({COUNT})\s+"
        rf"(?:(?!(?:and|or|per|{COUNT})\b)[a-z-]+\s+){{0,4}}{re.escape(category)}\b",
        re.IGNORECASE,
    )
    if not pattern.search(claim):
        return None
    figure_number = FIGURE.fullmatch(figure["label"])[1].casefold()
    for block in candidates:
        if block["kind"] != "text":
            continue
        sentences = SENTENCES.split(block["text"])
        for sentence in sentences:
            numbers = {match[1].casefold() for match in FIGURE.finditer(sentence)}
            seen = pattern.search(sentence)
            if numbers == {figure_number} and seen:
                text_count = parse_count(seen[1])
                visual_count = visual["visible_category_count"]
                if text_count != visual_count:
                    return {
                        "kind": "category_count", "quantity": f"number of {category}",
                        "text_bid": block["bid"], "text_quote": sentence, "text_value": str(text_count),
                        "visual_bid": figure["bid"], "visual_quote": ", ".join(visual["category_labels"]),
                        "visual_value": str(visual_count), "comparison_method": "category_labels",
                    }
    return None


def normalized(text):
    return " ".join(text.casefold().split())


def numeric_token(value):
    match = NUMBER.fullmatch(value.strip())
    if not match:
        return None
    token = match[0]
    return Decimal(token.rstrip("%").replace(",", "")), token.endswith("%")


def number_is_quoted(value, quote):
    return value in {numeric_token(match[0]) for match in NUMBER.finditer(quote)}


def model_comparison(llm, claim, candidates, figure, visual, trace):
    prose = dict([(b["bid"], b["text"]) for b in candidates if b["kind"] in {"text", "table"}][:4])
    if not prose:
        return None
    prompt = (
        "Extract a comparison of the SAME quantity or trend relevant to the hypothesis, "
        "for the same subjects, units and experimental conditions. Read prose and chart "
        "independently. Use category_count only for the full count of chart categories and "
        "an explicit count of those same categories in prose. For number, use exact printed "
        "numeric values with any percent sign. For direction, use the literal relation words "
        "higher, lower, equal, increases, decreases or unchanged. Quote exact spans "
        "from the cited prose and the chart observation. For category_count, the visual value "
        "and quote are supplied by the program, so leave those two fields empty. "
        "If the sources cannot be aligned, choose none and leave other fields empty. "
        "Return JSON only with fields " + ", ".join(COMPARISON_FIELDS) + ".\n"
        "Hypothesis: " + json.dumps(claim, ensure_ascii=False) + "\n"
        "Chart: " + json.dumps({key: visual[key] for key in (
            "label", "status", "observation", "limitations", "category_labels", "visible_category_count",
        )}, ensure_ascii=False) + "\n"
        "Text and table blocks: " + json.dumps(prose, ensure_ascii=False)
    )
    try:
        suggestion = llm.ask(
            "align_text_and_figure", "Align scientific evidence, without choosing a winner or verdict.",
            prompt, COMPARISON_SCHEMA, max_tokens=320,
        )
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        trace["evidence_alignment_error"] = str(error)
        return None
    trace["evidence_alignment"] = suggestion
    if not Draft202012Validator(COMPARISON_SCHEMA).is_valid(suggestion):
        return None
    kind = suggestion["kind"]
    text_quote = normalized(suggestion["text_quote"])
    observed_quote = normalized(suggestion["visual_quote"])
    if not text_quote or text_quote not in normalized(prose.get(suggestion["text_bid"], "")):
        return None
    text_value = suggestion["text_value"].strip()
    visual_value = suggestion["visual_value"].strip()
    if kind == "category_count":
        wanted = parse_count(text_value)
        seen = visual["visible_category_count"]
        counts = {parse_count(match[0]) for match in re.finditer(rf"\b(?:{COUNT})\b", text_quote)}
        if visual["status"] != "readable" or not seen or wanted is None or wanted not in counts or wanted == seen:
            return None
        visual_value = str(seen)
        suggestion = {**suggestion, "visual_quote": ", ".join(visual["category_labels"])}
    else:
        if not observed_quote or observed_quote not in normalized(visual["observation"]):
            return None
        if kind == "number":
            left, right = numeric_token(text_value), numeric_token(visual_value)
            if (left is None or right is None or left[1] != right[1] or left == right
                    or APPROXIMATE.search(text_quote) or APPROXIMATE.search(observed_quote)
                    or not number_is_quoted(left, text_quote) or not number_is_quoted(right, observed_quote)):
                return None
        elif kind == "direction":
            values = {text_value.casefold(), visual_value.casefold()}
            if (len(values) != 2 or not any(values <= group for group in DIRECTIONS)
                    or text_value.casefold() not in re.findall(r"\b\w+\b", text_quote)
                    or visual_value.casefold() not in re.findall(r"\b\w+\b", observed_quote)):
                return None
        else:
            return None
    if not suggestion["quantity"].strip():
        return None
    return {**suggestion, "visual_bid": figure["bid"], "visual_value": visual_value,
            "comparison_method": "aligned_observations"}


def reconcile(llm, claim, candidates, figure, visual, trace):
    return (category_comparison(claim, candidates, figure, visual)
            or model_comparison(llm, claim, candidates, figure, visual, trace))


def apply_conflict(result, conflict):
    text_id = conflict["text_bid"]
    visual_id = conflict["visual_bid"]
    quantity = conflict["quantity"]
    left = conflict["text_value"]
    right = conflict["visual_value"]
    return {
        **result,
        "verdict": "insufficient",
        "confidence": result["confidence"] if result["verdict"] == "insufficient" else min(result["confidence"], 0.5),
        "predicted_eids": [text_id, visual_id],
        "issue_tags": ["comparison_not_supported" if conflict["kind"] == "direction" else "numerical_inconsistency"],
        "rationale_short": (
            f"The prose ({text_id}) reports {left} and the figure ({visual_id}) gives {right} "
            f"for the same quantity ({quantity}). The sources disagree, leaving the claim unresolved."
        ),
    }
