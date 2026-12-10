"""Verify complete, explicitly scoped numeric claim patterns against table cells."""
import re
from decimal import Decimal

from src.evidence_conflict import parse_count
from src.table_tools import TableTools

AVERAGE = re.compile(
    r"On (?P<scope>[^,]+), introducing (?P<intervention>.+?) reduced (?P<metric>.+?) for all "
    r"(?P<count>\w+) (?:tested|evaluated) (?:models|systems|methods), with an average drop exceeding "
    r"(?P<threshold>\d+(?:\.\d+)?) (?P<unit>percentage points)\.", re.I,
)
RANK = re.compile(
    r"(?P<subjects>.+?) (?:had|have|recorded) the (?P<count>\w+) (?P<order>lowest|highest) "
    r"(?P<metric>.+?) among the (?P<total>\w+) (?:tested|evaluated) (?:models|systems|methods)\.", re.I,
)
MODES = re.compile(
    r"Both (?P<subjects>.+?) (?:obtained|had|recorded) (?P<degree>substantially )?"
    r"(?P<order>lower|higher) (?P<metric>.+?) when (?P<a>.+?) than when (?P<b>.+?)\.", re.I,
)
CHANGES = re.compile(
    r"Switching from (?P<old>.+?) to (?P<new>.+?)(?: input)? reduced (?P<metric>.+?) "
    r"(?P<order>less|more) for (?P<a>.+?) than for (?P<b>.+?) in both (?:the )?"
    r"(?P<c1>.+?) and (?P<c2>.+?) settings\.", re.I,
)


def fold(text):
    return " ".join(text.strip().casefold().split())


def aliases(column, text, metric=False):
    values = [column["name"], *column.get("aliases", [])]
    if metric:
        values = [column.get("metric", column["name"]), *column.get("metric_aliases", [])]
    names = {fold(value) for value in values}
    if fold(text) in names:
        return True
    named_metric = re.fullmatch(r"(.+?)\s+\(([^()]+)\)", text) if metric else None
    return bool(named_metric and all(fold(value) in names for value in named_metric.groups()))


def unique_columns(table, *conditions):
    matches = [
        [i + 1 for i, column in enumerate(table["columns"]) if condition(column)]
        for condition in conditions
    ]
    return [items[0] for items in matches] if all(len(items) == 1 for items in matches) else None


def cell_row(table, *values):
    target = {fold(value) for value in values}
    hits = [
        i + 1 for i, row in enumerate(table["rows"])
        if target <= {fold(value) for value in row if isinstance(value, str)}
    ]
    return hits[0] if len(hits) == 1 else None


def step(op, *inputs, number=1):
    return {"id": f"s{number}", "op": op, "inputs": list(inputs)}


def figures(result):
    return [Decimal(item["value"]) for item in result["result"]]


def average_proof(fields, table, bid, tools, prose):
    count = parse_count(fields["count"])
    if count != len(table["rows"]) or fold(table.get("scope", "")) != fold(fields["scope"]):
        return None
    cols = unique_columns(
        table,
        lambda c: c.get("role") == "baseline" and aliases(c, fields["metric"], metric=True),
        lambda c: c.get("role") == "intervention" and aliases(c, fields["metric"], metric=True)
        and aliases(c, fields["intervention"]),
    )
    if not cols:
        return None
    report = tools.execute([
        step("paired_differences", *(f"{bid}:c{c}" for c in cols)), step("mean", "s1", number=2),
    ])
    if report[1]["result"][0]["unit"] != fields["unit"].casefold():
        return None
    average, = figures(report[1])
    threshold = Decimal(fields["threshold"])
    drops = figures(report[0])
    ok = all(drop > 0 for drop in drops) and average > threshold
    explanation = (f"Across the {count} evaluated rows in {bid}, the before-minus-after differences are "
                   f"{', '.join(map(str, drops))} percentage points. Their mean is {average} percentage "
                   f"points, {'above' if average > threshold else 'not above'} {threshold}.")
    return ok, report, explanation, []


def rank_proof(fields, table, bid, tools, prose):
    names = re.split(r"\s+and\s+", fields["subjects"].strip(), flags=re.I)
    count, total = parse_count(fields["count"]), parse_count(fields["total"])
    if count != len(names) or total != len(table["rows"]):
        return None
    rows = [cell_row(table, name) for name in names]
    cols = unique_columns(table, lambda c: aliases(c, fields["metric"], metric=True))
    if not cols or None in rows or len(set(rows)) != count:
        return None
    op = "rank_ascending" if fields["order"].casefold() == "lowest" else "rank_descending"
    report = tools.execute([step(op, f"{bid}:c{cols[0]}")])
    rankings = {
        int(item["cells"][0].split(":")[1][1:]): item for item in report[0]["result"]
    }
    if sum(int(item["value"]) <= count for item in rankings.values()) != count:
        return None
    found = [rankings[r] for r in rows]
    ok = all(int(item["value"]) <= count for item in found)
    explanation = (
        f"Ranking all {total} rows by {fields['metric']} in {bid} gives "
        + ", ".join(f"{name} rank {item['value']} ({item['source_values'][0]['value']})"
                    for name, item in zip(names, found, strict=True))
        + f", where rank 1 is the {fields['order'].casefold()}."
    )
    return ok, report, explanation, []


def modes_proof(fields, table, bid, tools, prose):
    names = re.split(r"\s+and\s+", fields["subjects"], flags=re.I)
    cols = unique_columns(table, *[
        lambda c, side=side: aliases(c, fields["metric"], metric=True) and aliases(c, fields[side])
        for side in ("a", "b")
    ])
    rows = [cell_row(table, name) for name in names]
    if len(names) != 2 or not cols or cols[0] == cols[1] or None in rows or len(set(rows)) != 2:
        return None
    qualification = [
        block["bid"] for block in prose
        if re.search(r"\b(?:drop\w*|decreas\w*|increas\w*|ris\w*)\s+(?:sharply|substantially|markedly)\b",
                     block["text"], re.I)
    ]
    if fields["degree"] and not qualification:
        return None
    report = tools.execute([
        step("difference", *(f"{bid}:r{r}:c{c}" for c in cols), number=i)
        for i, r in enumerate(rows, 1)
    ])
    differences = [figures(result)[0] for result in report]
    ok = all(value < 0 if fields["order"].casefold() == "lower" else value > 0 for value in differences)
    explanation = (f"In {bid}, the first condition minus the second gives "
                   + " and ".join(f"{value} {result['result'][0]['unit']} for {name}"
                                  for name, value, result in zip(names, differences, report, strict=True))
                   + (f". The paper describes the change as sharp in {qualification[0]}."
                      if fields["degree"] else "."))
    return ok, report, explanation, [block["bid"] for block in prose]


def changes_proof(fields, table, bid, tools, prose):
    names, conditions = (fields["a"], fields["b"]), (fields["c1"], fields["c2"])
    cols = unique_columns(table, *[
        lambda c, label=label: aliases(c, fields["metric"], metric=True) and aliases(c, label)
        for label in conditions
    ])
    rows = [cell_row(table, name, fields[mode]) for name in names for mode in ("old", "new")]
    if not cols or cols[0] == cols[1] or None in rows or len(set(rows)) != 4:
        return None
    report = tools.execute([
        step("difference", f"{bid}:r{rows[2 * model]}:c{col}", f"{bid}:r{rows[2 * model + 1]}:c{col}",
             number=2 * model + i)
        for model in range(2) for i, col in enumerate(cols, 1)
    ])
    a1, a2, b1, b2 = [figures(result)[0] for result in report]
    ok = (all(value > 0 for value in (a1, a2, b1, b2))
          and (a1 < b1 and a2 < b2 if fields["order"].casefold() == "less" else a1 > b1 and a2 > b2))
    unit = report[0]["result"][0]["unit"]
    explanation = (f"Subtracting after from before in {bid} gives {a1} versus {b1} {unit} "
                   f"({conditions[0]}) and {a2} versus {b2} {unit} ({conditions[1]}), "
                   f"with {names[0]} listed first.")
    return ok, report, explanation, []


def numeric_proof(claim, groups):
    rules = [(AVERAGE, average_proof), (RANK, rank_proof), (MODES, modes_proof), (CHANGES, changes_proof)]
    for pattern, prove in rules:
        match = pattern.fullmatch(claim.strip())
        if not match:
            continue
        proofs = []
        for block, prose in groups:
            bid = block["bid"]
            tools = TableTools([block])
            if bid not in tools.tables:
                continue
            try:
                check = prove(match.groupdict(), tools.tables[bid], bid, tools, prose)
            except ValueError:
                continue
            if check:
                ok, report, explanation, related = check
                proofs.append({"verdict": "warranted" if ok else "contradicted",
                               "bids": [bid, *related], "rationale": explanation, "calculations": report})
        if not proofs:
            return None
        if len({proof["verdict"] for proof in proofs}) > 1:
            return {"verdict": "insufficient", "bids": list(dict.fromkeys(
                bid for proof in proofs for bid in proof["bids"]
            )), "rationale": "Comparable tables yield inconsistent results. " + " ".join(
                proof["rationale"] for proof in proofs
            ), "calculations": [item for proof in proofs for item in proof["calculations"]]}
        return proofs[0]
    return None


def apply_numeric_proof(result, proof):
    return {
        **result,
        "verdict": proof["verdict"],
        "confidence": result["confidence"] if result["verdict"] == proof["verdict"] else 0.5,
        "predicted_eids": proof["bids"],
        "issue_tags": [] if proof["verdict"] == "warranted" else ["numerical_inconsistency"],
        "rationale_short": proof["rationale"],
    }
