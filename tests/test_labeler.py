"""Tests for labeler_gui pure helpers (queue building, actions, mappings).

Run with either:
    python -m pytest tests -q
    python tests/test_labeler.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import labeler_gui as lg  # noqa: E402


class ActionTests(unittest.TestCase):
    def test_v5_categories_present(self):
        cats = [c for _k, c, _l in lg.ACTIONS if c]
        self.assertIn("Games", cats)
        self.assertIn("Films", cats)
        self.assertNotIn("Mobile Legends", cats)  # merged into Games (v5)


class FolderMappingTests(unittest.TestCase):
    def test_folder_for_every_action(self):
        for _key, cat, _label in lg.ACTIONS:
            if cat:
                self.assertIn(cat, lg.FOLDER_FOR)

    def test_folder_names_sane(self):
        self.assertEqual(lg.FOLDER_FOR["Games"], "Games")
        self.assertEqual(lg.FOLDER_FOR["Films"], "Films")
        self.assertEqual(lg.FOLDER_FOR["School/Code"], "School and Code")


class QueueTests(unittest.TestCase):
    def test_collect_queue_memes_filters_hints(self):
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        q = lg.collect_queue("memes", exts)
        self.assertTrue(all("meme" in h.lower() or "anime" in h.lower()
                            or "film" in h.lower() for _p, h in q))

    def test_collect_queue_all_excludes_labeled(self):
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        q = lg.collect_queue("all", exts)
        for path, _hint in q:
            self.assertFalse(lg.is_labeled(path),
                             f"already labeled: {path.name}")

    def test_collect_review_queue_prioritizes_focus(self):
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        q = lg.collect_review_queue(exts)
        # Queue may legitimately be empty once the latest _Review is labeled.
        self.assertTrue(all("_Review" in h for _p, h in q))
        if q:
            self.assertTrue(any("model=Memes" in h or "model=TikTok" in h
                                for _p, h in q[:30]))
        for path, _hint in q:
            self.assertFalse(lg.is_labeled(path),
                             f"already labeled: {path.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
