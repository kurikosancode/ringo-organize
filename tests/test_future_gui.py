"""Tests for future_gui pure helpers and model-probability alignment."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classify_v3 import align_model_probs  # noqa: E402
from future_gui import build_steps, parse_progress_line  # noqa: E402


class BuildStepsTests(unittest.TestCase):
    def test_two_steps_with_model_and_cache(self):
        steps = build_steps("in dir", "out dir", "model.npz", limit=25)
        self.assertEqual(len(steps), 2)
        self.assertIn("embeddings.py", steps[0][1])
        self.assertIn("--limit", steps[0])
        self.assertIn("classify_v3.py", steps[1][1])
        self.assertEqual(steps[1][steps[1].index("--model") + 1], "model.npz")
        self.assertTrue(any("embeddings_cache.npz" in p for p in steps[1]))

    def test_dry_run_flag(self):
        steps = build_steps("in", "out", "model.npz", dry_run=True)
        self.assertIn("--dry-run", steps[1])


class ParseProgressTests(unittest.TestCase):
    def test_tqdm_line(self):
        line = "Embedding:  42%|████▏ | 42/100 [00:05<00:07, 8.00img/s]"
        self.assertEqual(parse_progress_line(line), (42, 100))

    def test_plain_count_line(self):
        self.assertEqual(parse_progress_line("  300/1000"), (300, 1000))

    def test_other_lines(self):
        self.assertIsNone(parse_progress_line("Done. 5 files processed."))


class AlignModelProbsTests(unittest.TestCase):
    def test_reorders_and_zero_fills_missing(self):
        probs = np.array([[0.1, 0.7, 0.2]])
        out = align_model_probs(probs, ["Anime", "Games", "Films"],
                                ["Films", "Others", "Anime", "Games"])
        np.testing.assert_allclose(out, [[0.2, 0.0, 0.1, 0.7]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
