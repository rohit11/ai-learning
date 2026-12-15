import json
import math
import unittest

from llm_demo import DATA, causal_attention_row, inspect_tokens, softmax


class DemoTest(unittest.TestCase):
    def test_known_ids_and_exact_round_trip(self):
        data = json.loads(DATA.read_text())
        result = inspect_tokens(data["prompt"], data["encoding"])
        self.assertEqual([token for token, _ in result], [4827, 382, 290, 9029, 328, 8405, 30])
        self.assertEqual(b"".join(piece for _, piece in result).decode(), data["prompt"])
        unicode_text = "\tHello 👋 世界"
        self.assertEqual(b"".join(piece for _, piece in inspect_tokens(unicode_text, data["encoding"])).decode(), unicode_text)

    def test_softmax_temperature_and_stability(self):
        self.assertAlmostEqual(math.fsum(softmax([1000, 1001])), 1.0)
        self.assertGreater(max(softmax([1, 2], 0.5)), max(softmax([1, 2], 2)))
        with self.assertRaises(ValueError):
            softmax([1], 0)

    def test_causal_mask(self):
        row = causal_attention_row([1, 0], [[1, 0], [0, 1], [1, 1]], 1)
        self.assertEqual(row[-1], 0)
        self.assertAlmostEqual(sum(row), 1)
        self.assertGreater(row[0], row[1])


if __name__ == "__main__":
    unittest.main()
