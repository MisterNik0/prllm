import unittest

from src.agent import predict
from src.numeric_verdict import numeric_proof


TABLE = {
    "bid": "site-table", "kind": "table", "label": "Table 2", "section": "Results",
    "text": "Trial Systems. Runtime for Red, Blue, and Green under idle mode and network load.",
    "table": {
        "scope": "Trial Systems",
        "columns": [
            {"name": "System"},
            {"name": "Idle runtime", "metric": "RT", "metric_aliases": ["runtime", "runtimes"],
             "unit": "%", "role": "baseline", "aliases": ["idle mode"]},
            {"name": "Loaded runtime", "metric": "RT", "metric_aliases": ["runtime", "runtimes"],
             "unit": "%", "role": "intervention", "aliases": ["network load"]},
        ],
        "rows": [["Red", 90, 70], ["Blue", 80, 60], ["Green", 70, 50]],
    },
}
RANK = "Blue and Green had the two lowest loaded runtime among the three evaluated systems."
AVERAGE = (
    "On Trial Systems, introducing network load reduced runtime for all three tested systems, "
    "with an average drop exceeding 19 percentage points."
)


class NumericalProofTests(unittest.TestCase):
    def test_scoped_average_rejects_bad_scope_metric_and_strict_threshold(self):
        groups = [(TABLE, [])]
        self.assertEqual(numeric_proof(AVERAGE, groups)["verdict"], "warranted")
        self.assertEqual(numeric_proof(AVERAGE.replace("19", "20"), groups)["verdict"], "contradicted")
        self.assertIsNone(numeric_proof(AVERAGE.replace("Trial Systems", "Other Systems"), groups))
        self.assertIsNone(numeric_proof(AVERAGE.replace("runtime", "runtime (wrong)"), groups))
        self.assertIsNone(numeric_proof(AVERAGE.replace("three tested", "four tested"), groups))

    def test_rank_does_not_ignore_ties_at_cutoff(self):
        table = {**TABLE, "table": {**TABLE["table"], "columns": [
            {"name": "System"}, {"name": "loaded runtime", "unit": "ms"},
        ], "rows": [["Red", 70], ["Blue", 60], ["Green", 50]]}}
        self.assertEqual(numeric_proof(RANK, [(table, [])])["verdict"], "warranted")
        tied = {**table, "table": {**table["table"], "rows": [["Red", 60], ["Blue", 60], ["Green", 50]]}}
        self.assertIsNone(numeric_proof(RANK, [(tied, [])]))
        self.assertIsNone(numeric_proof(RANK + " They also used less power.", [(table, [])]))

    def test_python_proof_is_preserved_in_both_stages(self):
        class IncorrectModel:
            calls = []

            def ask(self, stage, _system, _prompt, _schema):
                if stage == "claim_analysis":
                    return {"search_terms": ["runtime", "load"]}
                return {"verdict": "insufficient", "confidence": 0.9,
                        "predicted_eids": ["site-table"], "issue_tags": [],
                        "rationale_short": "Model did not apply the calculation."}

        for self_check in (True, False):
            trace = {}
            result = predict(IncorrectModel(), {"instance_id": "generic", "claim": {"text": AVERAGE}},
                             {"paper_id": "generic", "blocks": [TABLE]}, 6000, trace,
                             top_k=2, self_check=self_check)
            self.assertEqual(trace["preliminary_model_result"]["verdict"], "insufficient")
            self.assertEqual(trace["preliminary"]["verdict"], "warranted")
            self.assertEqual(result["verdict"], "warranted")
            self.assertEqual(result["predicted_eids"], ["site-table"])
            if self_check:
                self.assertEqual(trace["self_check_result"]["verdict"], "insufficient")
                self.assertEqual(trace["numeric_proof_resolution"]["verdict"], "warranted")


if __name__ == "__main__":
    unittest.main()
