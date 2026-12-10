import unittest

from scripts.prepare_robustness import reformat_block


class RobustnessFormatTests(unittest.TestCase):
    def test_table_keeps_rows_and_cells(self):
        text = "Model | Before | After\nA | 80% | 50%\nB | 60% | 30%"
        new = reformat_block({"kind": "table", "text": text})
        parse = lambda value: [[cell.strip() for cell in row.split("|")]
                               for row in value.splitlines()]
        self.assertNotEqual(text, new)
        self.assertEqual(parse(text), parse(new))
