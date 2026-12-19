"""Unit tests for the GUI's pure helpers (no window needed).

Run with either:
    python -m pytest tests -q
    python tests/test_gui.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui import build_command, parse_progress  # noqa: E402


class ParseProgressTests(unittest.TestCase):
    def test_parses_progress_line(self):
        self.assertEqual(parse_progress("PROGRESS 300/1000"), (300, 1000))

    def test_ignores_other_lines(self):
        self.assertIsNone(parse_progress("Done. 5 files processed."))
        self.assertIsNone(parse_progress("PROGRESS nope"))
        self.assertIsNone(parse_progress(""))


class BuildCommandTests(unittest.TestCase):
    def test_defaults_copy_clip_no_limit(self):
        cmd = build_command("in dir", "out")
        self.assertIn("--no-progress", cmd)
        self.assertIn("--backend", cmd)
        self.assertNotIn("--move", cmd)
        self.assertNotIn("--dry-run", cmd)
        self.assertNotIn("--limit", cmd)
        self.assertNotIn("--ocr", cmd)

    def test_all_options(self):
        cmd = build_command("in", "out", backend="mock", mode="move",
                            ocr=True, dry_run=True, limit=50)
        for flag in ("--move", "--ocr", "--dry-run"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--limit") + 1], "50")
        self.assertEqual(cmd[cmd.index("--backend") + 1], "mock")


if __name__ == "__main__":
    unittest.main(verbosity=2)
