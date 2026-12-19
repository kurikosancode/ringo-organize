"""Tests for review_gui pure helpers and the move/undo file operations."""

import csv
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import review_gui as rg  # noqa: E402


class LatestSortedDirTests(unittest.TestCase):
    def test_prefers_newest_report_then_highest_version(self):
        import os
        import time

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            future = root / "sorted_future"
            future.mkdir()
            (future / "report.csv").write_text("filename\n", encoding="utf-8")
            self.assertEqual(rg.latest_sorted_dir(root), future)

            v7 = root / "sorted_v7"
            v7.mkdir()
            report = v7 / "report.csv"
            report.write_text("filename\n", encoding="utf-8")
            future_report = future / "report.csv"
            now = time.time()
            os.utime(report, (now, now))
            os.utime(future_report, (now - 60, now - 60))
            self.assertEqual(rg.latest_sorted_dir(root), v7)

            os.utime(future_report, (now + 60, now + 60))
            self.assertEqual(rg.latest_sorted_dir(root), future)


class LoadReviewItemsTests(unittest.TestCase):
    def make_output(self, tmp: Path):
        out = tmp / "sorted_vX"
        (out / "_Review").mkdir(parents=True)
        (out / "_Review" / "a.jpg").write_bytes(b"a")
        (out / "_Review" / "b.jpg").write_bytes(b"b")
        rows = [
            {"filename": "a.jpg", "predicted": "TikTok", "folder": "_Review",
             "confidence": "0.40", "margin": "0.10", "reason": "ambiguous",
             "status": "copied", "destination": "x", "scores": "TikTok:0.40",
             "source_path": "src/a.jpg", "ocr_preview": ""},
            {"filename": "b.jpg", "predicted": "Memes", "folder": "_Review",
             "confidence": "0.35", "margin": "0.02", "reason": "ambiguous",
             "status": "copied", "destination": "x", "scores": "Memes:0.35",
             "source_path": "src/b.jpg", "ocr_preview": ""},
            {"filename": "c.jpg", "predicted": "Anime", "folder": "Anime",
             "confidence": "0.90", "margin": "0.50", "reason": "confident",
             "status": "copied", "destination": "x", "scores": "Anime:0.90",
             "source_path": "src/c.jpg", "ocr_preview": ""},
        ]
        with (out / "report.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
        return out, rows

    def test_loads_only_review_files_that_exist(self):
        with tempfile.TemporaryDirectory() as td:
            out, _rows = self.make_output(Path(td))
            items, rows = rg.load_review_items(out)
            self.assertEqual([p.name for p, _r in items], ["a.jpg", "b.jpg"])
            self.assertEqual(len(rows), 3)

    def test_destination_avoids_collision(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "Anime").mkdir()
            (out / "Anime" / "a.jpg").write_bytes(b"old")
            dest = rg.destination_for("Anime", out, "a.jpg")
            self.assertEqual(dest.name, "a (1).jpg")


class MoveUndoTests(unittest.TestCase):
    def test_move_then_undo_restores_review_and_report(self):
        import tkinter as tk
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out = tmp / "sorted_vX"
            (out / "_Review").mkdir(parents=True)
            src = out / "_Review" / "a.jpg"
            src.write_bytes(b"image-a")
            rows = [{
                "filename": "a.jpg", "predicted": "TikTok", "folder": "_Review",
                "confidence": "0.40", "margin": "0.10", "reason": "ambiguous",
                "status": "copied", "destination": "x", "scores": "TikTok:0.40",
                "source_path": "src/a.jpg", "ocr_preview": "",
            }]
            root = tk.Tk(); root.withdraw()
            app = rg.ReviewApp(root, out, [(src, rows[0])], rows)
            app._choose("o")  # Others
            self.assertFalse(src.exists())
            self.assertTrue((out / "Others" / "a.jpg").exists())
            self.assertEqual(rows[0]["folder"], "Others")
            app._undo()
            self.assertTrue(src.exists())
            self.assertFalse((out / "Others" / "a.jpg").exists())
            self.assertEqual(rows[0]["folder"], "_Review")
            app._save()
            root.destroy()

    def test_trash_move_does_not_delete(self):
        import tkinter as tk
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out = tmp / "sorted_vX"
            (out / "_Review").mkdir(parents=True)
            src = out / "_Review" / "junk.jpg"
            src.write_bytes(b"junk")
            rows = [{
                "filename": "junk.jpg", "predicted": "Others", "folder": "_Review",
                "confidence": "0.30", "margin": "0.01", "reason": "ambiguous",
                "status": "copied", "destination": "x", "scores": "Others:0.30",
                "source_path": "src/junk.jpg", "ocr_preview": "",
            }]
            root = tk.Tk(); root.withdraw()
            app = rg.ReviewApp(root, out, [(src, rows[0])], rows)
            app._choose("t")
            self.assertTrue((out / "_Trash" / "junk.jpg").exists())
            self.assertEqual(rows[0]["status"], "moved_to_trash")
            root.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
