import unittest

from src.baseline import judge


class DuplicateCitationModel:
    def __init__(self, bids):
        self.raw = {"verdict": "warranted", "confidence": 0.9,
                    "predicted_eids": bids, "issue_tags": [],
                    "rationale_short": "The article reports the stated result."}

    def ask(self, *args):
        return self.raw


class CitationTests(unittest.TestCase):
    def test_duplicates_are_removed_without_modifying_model_response(self):
        row = {"instance_id": "test", "claim": {"text": "The article reports the result."}}
        blocks = [{"bid": name, "kind": "text", "text": "Results."} for name in ("b001", "b002")]
        model = DuplicateCitationModel(["b002", "b001", "b002"])
        result = judge(model, "self_check", row, blocks, "")
        self.assertEqual(result["predicted_eids"], ["b002", "b001"])
        self.assertEqual(model.raw["predicted_eids"], ["b002", "b001", "b002"])

    def test_unknown_ids_still_fail(self):
        row = {"instance_id": "test", "claim": {"text": "The article reports the result."}}
        blocks = [{"bid": "b001", "kind": "text", "text": "Results."}]
        with self.assertRaisesRegex(ValueError, "unknown predicted_eids"):
            judge(DuplicateCitationModel(["b999", "b999"]), "baseline", row, blocks, "")
