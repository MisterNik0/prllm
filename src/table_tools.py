"""Execute allowlisted calculations over table cells using decimal arithmetic."""
import csv
import re
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from statistics import median

NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(%|‰)?")
OPERATIONS = {
    "lookup", "difference", "paired_differences", "ratio", "relative_change", "compare",
    "sum", "mean", "median", "min", "max", "count", "rank_ascending", "rank_descending",
}


def table_data(block):
    if "table" in block:
        return block["table"]

    def markdown(line):
        return [cell.strip() for cell in line.strip("|").split("|")]

    lines = [line.strip() for line in block["text"].splitlines() if line.strip()]
    for i, line in enumerate(lines[:-1]):
        if "|" in line and all(re.fullmatch(r":?-{3,}:?", cell) for cell in markdown(lines[i + 1])):
            header = markdown(line)
            rows = []
            for candidate in lines[i + 2:]:
                if "|" not in candidate:
                    break
                rows.append(markdown(candidate))
            return {"columns": [{"name": name} for name in header], "rows": rows}
        if "\t" in line:
            rows = list(csv.reader(lines[i:], delimiter="\t"))
            return {"columns": [{"name": name} for name in rows[0]], "rows": rows[1:]}
    return None


@dataclass(frozen=True)
class Value:
    number: Decimal | str
    metric: str
    unit: str
    cells: tuple[str, ...]

    def as_json(self):
        return {"value": str(self.number), "unit": self.unit, "metric": self.metric,
                "cells": list(self.cells)}


class TableTools:
    def __init__(self, blocks):
        self.tables = {}
        self.rejected = {}
        for block in blocks:
            bid = block["bid"]
            table = table_data(block)
            if not table:
                self.rejected[bid] = "No structured, Markdown or TSV cells"
                continue
            columns, rows = table["columns"], table["rows"]
            if (not columns or not rows or any(len(row) != len(columns) for row in rows)
                    or len({column["name"].strip().casefold() for column in columns}) != len(columns)):
                self.rejected[bid] = "Empty or nonrectangular table, or ambiguous headers"
                continue
            self.tables[bid] = table

    def catalog(self):
        return {
            bid: {
                "columns": {f"c{number}": column for number, column in enumerate(table["columns"], 1)},
                "rows": {f"r{number}": row for number, row in enumerate(table["rows"], 1)},
            }
            for bid, table in self.tables.items()
        }

    def resolve(self, reference, results):
        if reference in results:
            return results[reference]
        match = re.fullmatch(r"([^:]+):(?:(r[1-9]\d*):)?(c[1-9]\d*)", reference)
        if not match or match[1] not in self.tables:
            raise ValueError(f"Unknown table, cell or earlier step: {reference}")
        bid, row_id, column_id = match.groups()
        table = self.tables[bid]
        c = int(column_id[1:]) - 1
        indices = [int(row_id[1:]) - 1] if row_id else range(len(table["rows"]))
        if c >= len(table["columns"]) or max(indices) >= len(table["rows"]):
            raise ValueError(f"Cell outside table: {reference}")
        column = table["columns"][c]
        metric = column.get("metric", column["name"])
        header_unit = re.search(r"[([]\s*(%|‰)\s*[)\]]\s*$", column["name"])
        unit = column.get("unit", header_unit[1] if header_unit else "")
        values = []
        for r in indices:
            cell_id = f"{bid}:r{r + 1}:{column_id}"
            raw = table["rows"][r][c]
            if raw is None or str(raw).strip().casefold() in {"", "na", "n/a", "nan", "-", "–", "—"}:
                raise ValueError(f"Missing value in {cell_id}")
            value = str(raw).strip().replace("−", "-")
            numeric = NUMBER.fullmatch(value)
            if numeric and numeric[2] and unit and numeric[2] != unit:
                raise ValueError(f"Cell and column units disagree in {cell_id}")
            number = Decimal(numeric[1]) if numeric else str(raw).strip()
            values.append(Value(number, metric, numeric[2] if numeric and numeric[2] else unit, (cell_id,)))
        return values

    def execute(self, steps):
        results, report = {}, []
        with localcontext() as context:
            context.prec = 28
            for step in steps:
                step_id, operation = step["id"], step["op"]
                if not re.fullmatch(r"s[1-9]\d*", step_id) or step_id in results:
                    raise ValueError(f"Invalid or duplicate step ID: {step_id}")
                groups = [self.resolve(ref, results) for ref in step["inputs"]]
                try:
                    values = calculate(operation, groups)
                except DecimalException as error:
                    raise ValueError(f"Invalid arithmetic in {step_id}: {error}") from error
                results[step_id] = values
                report.append({**step, "result": [self.describe(value) for value in values]})
        return report

    def describe(self, value):
        record = value.as_json()
        if len(value.cells) <= 2:
            sources = []
            for cell in value.cells:
                bid, row_id, column_id = cell.split(":")
                table = self.tables[bid]
                row = table["rows"][int(row_id[1:]) - 1]
                c = int(column_id[1:]) - 1
                label = [item for item in row if isinstance(item, str) and not NUMBER.fullmatch(item)]
                sources.append({"row_labels": label, "column": table["columns"][c]["name"],
                                "value": row[c]})
            record["source_values"] = sources
        return record


def compatible(values):
    if not values or any(not isinstance(value.number, Decimal) for value in values):
        raise ValueError("The operation requires numeric cells")
    key = {(value.metric, value.unit) for value in values}
    if len(key) != 1:
        raise ValueError("The cells have different metrics or units")
    return values[0].metric, values[0].unit


def binary(operation, left, right):
    metric, unit = compatible([left, right])
    a, b = left.number, right.number
    if operation == "compare":
        answer = "greater" if a > b else "less" if a < b else "equal"
        return Value(answer, metric, "", (*left.cells, *right.cells))
    if operation == "difference":
        derived_unit = {"%": "percentage points", "‰": "permille points"}.get(unit, unit)
        return Value(a - b, f"change in {metric}", derived_unit, (*left.cells, *right.cells))
    if b == 0:
        raise ValueError("Cannot divide by zero")
    if operation == "ratio":
        return Value(a / b, f"ratio of {metric}", "ratio", (*left.cells, *right.cells))
    return Value((a - b) / b * 100, f"relative change in {metric}", "%", (*left.cells, *right.cells))


def calculate(operation, groups):
    values = [value for group in groups for value in group]
    if operation == "lookup":
        return values
    if operation == "count":
        return [Value(Decimal(len(values)), "count", "", tuple(cell for value in values for cell in value.cells))]
    if operation == "paired_differences":
        if len(groups) != 2 or [v.cells[0].rsplit(":", 1)[0] for v in groups[0]] != [
            v.cells[0].rsplit(":", 1)[0] for v in groups[1]
        ]:
            raise ValueError("Paired columns must have the same table and rows in the same order")
        return [binary("difference", left, right) for left, right in zip(*groups, strict=True)]
    if operation in {"difference", "ratio", "relative_change", "compare"}:
        if len(groups) != 2 or any(len(group) != 1 for group in groups):
            raise ValueError("This operation needs two individual cells or scalar results")
        return [binary(operation, *values)]

    metric, unit = compatible(values)
    if operation.startswith("rank_"):
        ordered = sorted(values, key=lambda value: value.number, reverse=operation == "rank_descending")
        rank_by_value = {}
        for position, value in enumerate(ordered, 1):
            rank_by_value.setdefault(value.number, position)
        return [Value(Decimal(rank_by_value[value.number]), f"rank by {metric}", "", value.cells)
                for value in ordered]
    numbers = [value.number for value in values]
    aggregate = {"sum": sum, "mean": lambda xs: sum(xs) / len(xs), "median": median,
                 "min": min, "max": max}
    if operation not in aggregate:
        raise ValueError(f"Unknown operation: {operation}")
    return [Value(aggregate[operation](numbers), metric, unit, tuple(
        cell for value in values for cell in value.cells
    ))]
