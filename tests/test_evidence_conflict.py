import unittest

from src.agent import predict
from src.evidence_conflict import category_comparison, model_comparison


FIGURE = {
    "bid": "b002", "kind": "caption", "page": 2, "label": "Figure 1",
    "text": "Figure 1: Distribution of scores across different sites.",
}
PROSE = {
    "bid": "b001", "kind": "text", "page": 2,
    "text": "As shown in Figure 1, results were collected across three study sites.",
}
CLAIM = {"instance_id": "test", "claim": {"text": "The study reports results across three sites."}}
VISUAL = {
    "bid": "b002", "label": "Figure 1", "status": "readable",
    "category_labels": ["North", "South"], "visible_category_count": 2,
    "observation": "The horizontal axis contains two site labels.", "limitations": "",
}


class ModelThatMistakesTheCount:
    def __init__(self):
        self.calls = []

    def ask(self, stage, _system, _prompt, _schema):
        self.calls.append(stage)
        if stage == "claim_analysis":
            return {"search_terms": ["study sites"]}
        return {
            "verdict": "warranted", "confidence": 1.0, "predicted_eids": ["b001"],
            "issue_tags": [], "rationale_short": "The sources both show three sites.",
        }


class FixedFigureReader:
    def read(self, _paper_id, figure):
        if figure["bid"] != VISUAL["bid"]:
            raise AssertionError("Wrong figure")
        return VISUAL.copy()


class ConflictTests(unittest.TestCase):
    def test_conflict_survives_both_text_verdicts(self):
        for self_check in (False, True):
            with self.subTest(self_check=self_check):
                llm = ModelThatMistakesTheCount()
                trace = {}
                result = predict(llm, CLAIM, {"paper_id": "test", "blocks": [PROSE, FIGURE]},
                                 2000, trace, top_k=2, self_check=self_check, vision=FixedFigureReader())
                self.assertEqual(result["verdict"], "insufficient")
                self.assertEqual(result["predicted_eids"], ["b001", "b002"])
                self.assertEqual(trace["preliminary"]["verdict"], "warranted")
                if self_check:
                    self.assertEqual(trace["self_check_result"]["verdict"], "warranted")
                self.assertEqual(trace["evidence_conflict"]["visual_value"], "2")

    def test_incomplete_or_matching_chart_does_not_override(self):
        for reading in ({**VISUAL, "status": "partial"}, {**VISUAL, "visible_category_count": 3}):
            self.assertIsNone(category_comparison(CLAIM["claim"]["text"], [PROSE], FIGURE, reading))

    def test_numeric_comparison_requires_exact_quotations_and_units(self):
        class Aligner:
            suggestion = {
                "kind": "number", "quantity": "test accuracy", "text_bid": "b001",
                "text_quote": "Test accuracy was 82%.", "text_value": "82%",
                "visual_quote": "Test accuracy: 80.0%.", "visual_value": "80.0%",
            }

            def ask(self, *_args, **_kwargs):
                return self.suggestion

        model = Aligner()
        prose = [{**PROSE, "text": "Test accuracy was 82%."}]
        chart = {**VISUAL, "observation": "Test accuracy: 80.0%."}
        conflict = model_comparison(model, "Accuracy is 82%.", prose, FIGURE, chart, {})
        self.assertEqual(conflict["visual_value"], "80.0%")
        for change in ({"text_quote": "82.0%"}, {"visual_value": "80.0"}, {"visual_value": "79%"}):
            with self.subTest(change=change):
                model.suggestion = {**Aligner.suggestion, **change}
                self.assertIsNone(model_comparison(model, "Accuracy is 82%.", prose, FIGURE, chart, {}))


if __name__ == "__main__":
    unittest.main()
