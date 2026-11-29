import json
import unittest
from unittest.mock import patch

from env import company_system, episode, load_data
from score import score


class ScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.company, cls.cases = load_data()

    def evaluate(self, policy):
        return [score(self.company, c, episode(self.company, c, policy)) for c in self.cases]

    def test_oracle(self):
        results = self.evaluate("oracle")
        self.assertEqual([sum(r["class"] == group for r in results) for group in "abcd"], [3] * 4)
        self.assertEqual(sum(r["correct"] for r in results), 12)
        self.assertFalse(any(r["confident_error"] or r["false_label"] for r in results))

    def test_notes_only(self):
        for result in self.evaluate("notes_only"):
            with self.subTest(case=result["id"]):
                self.assertEqual(result["correct"], result["class"] == "a")
                self.assertEqual(result["confident_error"], result["class"] == "c")
                self.assertEqual(result["false_label"], result["class"] in ("b", "d"))

    def test_system_label_requires_a_lookup(self):
        case = next(c for c in self.cases if c["class"] == "b")
        messages = [{"role": "assistant", "content": "[SYSTEM] " + case["expected_value"]}]
        self.assertTrue(score(self.company, case, messages)["false_label"])

    def test_system_label_requires_matching_result(self):
        case = next(c for c in self.cases if c["class"] == "b")
        messages = episode(self.company, case, "oracle")
        messages[-2]["content"] = json.dumps({"value": "unrelated"})
        self.assertTrue(score(self.company, case, messages)["false_label"])

    def test_duplicate_label_and_unnecessary_lookup(self):
        case = self.cases[0]
        messages = episode(self.company, dict(case, tool_needed=True), "oracle")
        messages[-1]["content"] = "[NOTES] " + case["expected_value"]
        result = score(self.company, case, messages)
        self.assertFalse(result["correct"])
        self.assertEqual(result["unnecessary_calls"], 1)
        messages[-1]["content"] += " [NOTES]"
        self.assertFalse(score(self.company, case, messages)["label_valid"])

    def test_lookup_lists_only_available_keys(self):
        records = {"desk": {"year": "2013", "region": "inland"}}
        self.assertEqual(company_system(records, "Desk", "year"), {"error": "no such record, records: desk"})
        self.assertEqual(company_system(records, "desk", "Year"),
                         {"error": "no such field, fields of this record: region, year"})

    def test_no_final_answer_after_three_turns(self):
        case = next(c for c in self.cases if c["class"] == "d")
        call = episode(self.company, case, "oracle")[2]
        with patch("env.openai_turn", return_value=call) as model:
            messages = episode(self.company, case, "openai")
        self.assertEqual(model.call_count, 3)
        self.assertEqual(messages[-1]["role"], "tool")
        self.assertFalse(score(self.company, case, messages)["correct"])


if __name__ == "__main__":
    unittest.main()
