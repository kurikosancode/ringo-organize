"""Tests for the unified app shell (tabs construct without launching runs)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tkinter as tk  # noqa: E402

from app_gui import TAB_LABELS, UnifiedApp  # noqa: E402


class UnifiedAppTests(unittest.TestCase):
    def test_all_tabs_construct(self):
        root = tk.Tk()
        root.withdraw()
        try:
            app = UnifiedApp(root, start_tab="classify")
            self.assertEqual(len(app._segment_btns), len(TAB_LABELS))
            texts = [b.cget("text") for b in app._segment_btns.values()]
            self.assertEqual(texts, list(TAB_LABELS.values()))
            self.assertIsNotNone(app.classify_app)
            self.assertIsNotNone(app.train_app)
            self.assertEqual(app._theme.get(), "light")  # light is default
        finally:
            root.destroy()

    def test_start_tab_selects_requested_tab(self):
        root = tk.Tk()
        root.withdraw()
        try:
            app = UnifiedApp(root, start_tab="review")
            self.assertEqual(app._current_tab, "review")
            selected = [k for k, b in app._segment_btns.items()
                        if str(b.cget("style")) == "SegmentSelected.TButton"]
            self.assertEqual(selected, ["review"])
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
