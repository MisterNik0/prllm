import unittest

from src.table_evidence import calculate_evidence, explicit_differences, explicit_rank, table_context
from src.table_tools import TableTools


TABLE = {
    "bid": "results", "kind": "table", "label": "Table 8", "section": "Results",
    "text": "Trial durations",
    "table": {
        "columns": [
            {"name": "Site"},
            {"name": "Before", "metric": "duration", "unit": "ms"},
            {"name": "After", "metric": "duration", "unit": "ms"},
            {"name": "Samples", "metric": "samples", "unit": "count"},
        ],
        "rows": [["North", 40, 20, 6], ["South", 30, 25, 4], ["West", 20, 20, 3]],
    },
}


class TableToolsTests(unittest.TestCase):
    def test_paired_aggregation_keeps_exact_cells(self):
        steps = [
            {"id": "s1", "op": "paired_differences", "inputs": ["results:c2", "results:c3"]},
            {"id": "s2", "op": "mean", "inputs": ["s1"]},
            {"id": "s3", "op": "median", "inputs": ["s1"]},
        ]
        result = TableTools([TABLE]).execute(steps)
        self.assertEqual([x["value"] for x in result[0]["result"]], ["20", "5", "0"])
        self.assertEqual(result[1]["result"][0]["value"], "8.333333333333333333333333333")
        self.assertEqual(result[2]["result"][0]["value"], "5")
        self.assertEqual(result[0]["result"][1]["cells"], ["results:r2:c2", "results:r2:c3"])

    def test_ranking_ties_and_other_operations(self):
        cases = [
            ("rank_ascending", ["results:c3"], ["1", "1", "3"]),
            ("relative_change", ["results:r1:c2", "results:r1:c3"], ["100"]),
            ("ratio", ["results:r1:c2", "results:r1:c3"], ["2"]),
            ("compare", ["results:r1:c2", "results:r1:c3"], ["greater"]),
            ("sum", ["results:c4"], ["13"]),
            ("min", ["results:c4"], ["3"]),
            ("max", ["results:c4"], ["6"]),
            ("count", ["results:c4"], ["3"]),
        ]
        for operation, inputs, expected in cases:
            with self.subTest(operation=operation):
                result, = TableTools([TABLE]).execute([{"id": "s1", "op": operation, "inputs": inputs}])
                self.assertEqual([value["value"] for value in result["result"]], expected)

    def test_rejects_mixed_metrics_and_missing_cells(self):
        for inputs, message in (
            (["results:r1:c2", "results:r1:c4"], "different metrics or units"),
            (["results:r8:c2", "results:r1:c2"], "outside table"),
            (["s2", "results:r1:c2"], "Unknown"),
        ):
            with self.subTest(inputs=inputs), self.assertRaisesRegex(ValueError, message):
                TableTools([TABLE]).execute([{"id": "s1", "op": "difference", "inputs": inputs}])

    def test_markdown_and_tsv_tables_from_other_papers(self):
        for text in (
            "| Treatment | Yield (%) |\n| --- | --- |\n| A | 17.50 |\n| B | 12.25 |",
            "Treatment\tYield (%)\nA\t17.50\nB\t12.25",
        ):
            with self.subTest(text=text):
                tools = TableTools([{"bid": "results", "kind": "table", "text": text}])
                row, = tools.execute([
                    {"id": "s1", "op": "difference", "inputs": ["results:r1:c2", "results:r2:c2"]},
                ])
                value, = row["result"]
                self.assertEqual(value["value"], "5.25")
                self.assertEqual(value["unit"], "percentage points")

    def test_reference_finds_table_and_its_definition(self):
        intro = {"bid": "claim", "kind": "text", "section": "Results", "text": "Table 8 compares site durations."}
        definition = {"bid": "conditions", "kind": "text", "section": "Results",
                      "text": "Before and after refer to the same instrument calibration."}
        groups = table_context([intro, TABLE, definition], [intro], 2)
        self.assertEqual(groups, [(TABLE, [intro, definition])])

    def test_explicit_rank_selects_only_an_unambiguous_named_column(self):
        tools = TableTools([TABLE])
        self.assertEqual(explicit_rank("The lowest After duration was reported at two sites.", tools), [
            {"id": "s1", "op": "rank_ascending", "inputs": ["results:c3"]},
        ])
        self.assertEqual(explicit_rank("The best After duration was reported at two sites.", tools), [])

    def test_explicit_transition_holds_the_other_group_column_fixed(self):
        table = {
            **TABLE,
            "table": {
                "columns": [{"name": "Site"}, {"name": "Mode"}, {"name": "Runtime", "unit": "ms"}],
                "rows": [["North", "old", 50], ["North", "new", 40], ["South", "old", 80], ["South", "new", 30]],
            },
        }
        tools = TableTools([table])
        steps = explicit_differences("Switching from old to new reduced runtime at North and South.", tools)
        report = tools.execute(steps)
        self.assertEqual([row["result"][0]["value"] for row in report], ["10", "50"])
        self.assertEqual(report[1]["result"][0]["source_values"][0]["row_labels"], ["South", "old"])

    def test_planner_retries_invalid_cells_and_logs_results(self):
        class Planner:
            calls = 0

            def ask(self, *_args, **_kwargs):
                self.calls += 1
                row = "r90" if self.calls == 1 else "r1"
                return {"steps": [{"id": "s1", "op": "lookup", "inputs": [f"results:{row}:c2"]}]}

        trace = {}
        text = calculate_evidence(Planner(), "The North duration was 40 ms.", [(TABLE, [])], trace)
        self.assertIn("outside table", trace["table_plan_attempts"][0]["error"])
        self.assertIn("results:r1:c2", text)
        self.assertEqual(trace["table_calculations"][0]["result"][0]["value"], "40")


if __name__ == "__main__":
    unittest.main()
