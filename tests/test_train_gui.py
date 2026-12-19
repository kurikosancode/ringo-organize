"""Tests for train_gui pure helpers."""

import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_gui import build_train_steps, default_model_path, parse_progress_line  # noqa: E402


class BuildTrainStepsTests(unittest.TestCase):
    def test_embed_then_train_exclude_others(self):
        steps = build_train_steps("model_v9.npz")
        self.assertEqual(len(steps), 2)
        self.assertIn("embeddings.py", steps[0][1])
        self.assertIn("train_fewshot.py", steps[1][1])
        self.assertIn("--exclude-others", steps[1])
        self.assertEqual(steps[1][steps[1].index("--out") + 1], "model_v9.npz")

    def test_optional_classify_step(self):
        steps = build_train_steps("m.npz", "input_dir", "output_dir")
        self.assertEqual(len(steps), 3)
        self.assertIn("classify_v3.py", steps[2][1])
        self.assertEqual(steps[2][steps[2].index("--model") + 1], "m.npz")


class DefaultModelPathTests(unittest.TestCase):
    def test_timestamped_name(self):
        path = default_model_path(datetime(2026, 12, 18, 9, 30, 5))
        self.assertTrue(path.name.startswith("fewshot_model_20261218_093005"))


class ParseProgressTests(unittest.TestCase):
    def test_tqdm_and_plain(self):
        self.assertEqual(parse_progress_line("Embedding: 50%|x| 5/10 [00:01<00:01]"), (5, 10))
        self.assertEqual(parse_progress_line("  5/10"), (5, 10))
        self.assertIsNone(parse_progress_line("Done."))


if __name__ == "__main__":
    unittest.main(verbosity=2)
