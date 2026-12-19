"""Tests for the organizer. Uses the mock backend — no model download needed.

Run with either:
    python -m pytest tests -q
    python tests/test_organizer.py
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classifier import OptionalOcr, decide  # noqa: E402
from organize import load_config, main  # noqa: E402

CONFIG = load_config(Path(__file__).resolve().parent.parent / "config.yaml")


def make_image(path: Path) -> Path:
    """Write a tiny valid PNG unique to its filename (falls back to raw
    bytes without Pillow). Uniqueness matters: identical bytes would be
    flagged as exact duplicates by the organizer."""
    seed = sum(path.name.encode())
    color = (seed % 256, (seed * 7) % 256, (seed * 13) % 256)
    try:
        from PIL import Image
        Image.new("RGB", (8, 8), color).save(path)
    except ImportError:
        path.write_bytes(b"\x89PNG\r\n\x1a\nfake-" + path.name.encode())
    return path


class DecideTests(unittest.TestCase):
    def test_confident_goes_to_category(self):
        scores = {"Duolingo": 0.85, "Anime": 0.05, "Games": 0.04,
                  "Memes": 0.03, "Others": 0.03, "Films": 0.01,
                  "YouTube": 0.01, "Facebook": 0.01, "TikTok": 0.01,
                  "School/Code": 0.01}
        d = decide(scores, "", CONFIG)
        self.assertEqual(d.label, "Duolingo")
        self.assertEqual(d.folder, "Duolingo")

    def test_low_confidence_goes_to_review(self):
        scores = {"Duolingo": 0.24, "Anime": 0.22, "Games": 0.20,
                  "Memes": 0.18, "Others": 0.16, "Films": 0.05,
                  "YouTube": 0.03, "Facebook": 0.01, "TikTok": 0.01,
                  "School/Code": 0.0}
        d = decide(scores, "", CONFIG)
        self.assertEqual(d.folder, "_Review")

    def test_ambiguous_margin_goes_to_review(self):
        scores = {"Duolingo": 0.02, "Anime": 0.44, "Games": 0.40,
                  "Memes": 0.03, "Others": 0.03, "Films": 0.02,
                  "YouTube": 0.02, "Facebook": 0.01, "TikTok": 0.01,
                  "School/Code": 0.02}
        d = decide(scores, "", CONFIG)
        self.assertEqual(d.folder, "_Review")
        self.assertIn("ambiguous", d.reason)

    def test_ocr_keywords_tip_borderline_case(self):
        scores = {"Duolingo": 0.05, "Anime": 0.30, "Games": 0.30,
                  "Memes": 0.15, "Others": 0.20, "Films": 0.02,
                  "YouTube": 0.02, "Facebook": 0.02, "TikTok": 0.02,
                  "School/Code": 0.02}
        plain = decide(scores, "", CONFIG)
        with_ocr = decide(scores, "MOONTON SAVAGE turret", CONFIG)
        self.assertNotEqual(plain.label, "Games")
        self.assertEqual(with_ocr.label, "Games")
        self.assertGreater(with_ocr.scores["Games"],
                           plain.scores["Games"])


    def test_meme_caption_position_tips_anime_to_memes(self):
        scores = {"Duolingo": 0.10, "Anime": 0.40, "Games": 0.05,
                  "Memes": 0.30, "Others": 0.15, "Films": 0.02,
                  "YouTube": 0.02, "Facebook": 0.01, "TikTok": 0.02,
                  "School/Code": 0.03}
        plain = decide(scores, "", CONFIG)
        captioned = decide(scores, "", CONFIG,
                           {"top_caption": True, "bottom_caption": True})
        self.assertEqual(plain.label, "Anime")
        self.assertEqual(captioned.label, "Memes")


class OcrFeatureTests(unittest.TestCase):
    @staticmethod
    def fake_engine(result):
        class FakeEngine:
            def __call__(self, path):
                return result, 0.0
        return FakeEngine()

    def test_detects_top_and_bottom_captions(self):
        result = [
            [[[0, 20], [400, 20], [400, 100], [0, 100]], "IS THIS YOUR", 0.9],
            [[[0, 1800], [400, 1800], [400, 1950], [0, 1950]],
             "GIRLFRIEND OR SOMETHING", 0.9],
        ]
        ocr = OptionalOcr(engine=self.fake_engine(result))
        text, feats = ocr.extract_features("whatever.png")
        self.assertIn("IS THIS YOUR", text)
        self.assertTrue(feats["top_caption"])
        self.assertTrue(feats["bottom_caption"])

    def test_small_mixed_case_text_is_not_a_caption(self):
        result = [
            [[[0, 20], [400, 20], [400, 40], [0, 40]],
             "Channel analytics", 0.9],
        ]
        ocr = OptionalOcr(engine=self.fake_engine(result))
        _text, feats = ocr.extract_features("whatever.png")
        self.assertFalse(feats["top_caption"])
        self.assertFalse(feats["bottom_caption"])


class EndToEndMockTests(unittest.TestCase):
    def run_organizer(self, tmp: Path, extra_args=()) -> list[dict]:
        src = tmp / "input"
        src.mkdir(exist_ok=True)
        make_image(src / "screenshot_duolingo_001.png")
        make_image(src / "screenshot_anime_001.png")
        make_image(src / "screenshot_mlbb_001.png")
        make_image(src / "screenshot_meme_001.png")
        make_image(src / "screenshot_20260101_120000.png")  # no hint -> review
        # Exact duplicate of the duolingo file under a different name.
        (src / "screenshot_duolingo_copy.png").write_bytes(
            (src / "screenshot_duolingo_001.png").read_bytes())

        out = tmp / "sorted"
        code = main([str(src), "--output", str(out), "--backend", "mock",
                     *extra_args])
        self.assertEqual(code, 0)
        with open(out / "report.csv", newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def test_copy_mode_sorts_and_preserves_originals(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rows = self.run_organizer(tmp)
            out = tmp / "sorted"

            self.assertTrue((out / "Duolingo" / "screenshot_duolingo_001.png").exists())
            self.assertTrue((out / "Anime" / "screenshot_anime_001.png").exists())
            self.assertTrue((out / "Games" / "screenshot_mlbb_001.png").exists())
            self.assertTrue((out / "Memes" / "screenshot_meme_001.png").exists())
            self.assertTrue((out / "_Review" / "screenshot_20260101_120000.png").exists())

            by_name = {r["filename"]: r for r in rows}
            self.assertEqual(by_name["screenshot_duolingo_copy.png"]["status"],
                             "duplicate")
            self.assertEqual(by_name["screenshot_meme_001.png"]["predicted"],
                             "Memes")
            self.assertEqual(by_name["screenshot_meme_001.png"]["status"],
                             "copied")

            # Originals untouched: all 6 inputs still present.
            self.assertEqual(len(list((tmp / "input").glob("*.png"))), 6)

    def test_rerun_into_same_output_does_not_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self.run_organizer(tmp)
            self.run_organizer(tmp)  # second run, same output folder
            out = tmp / "sorted"
            pngs = list(out.rglob("*.png"))
            # 5 unique images filed once; no _1 suffixed copies.
            self.assertEqual(len(pngs), 5)
            self.assertFalse(any(p.stem.endswith("_1") for p in pngs))

    def test_dry_run_copies_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rows = self.run_organizer(tmp, extra_args=["--dry-run"])
            out = tmp / "sorted"
            self.assertTrue(all(r["status"] in ("dry-run", "duplicate")
                                for r in rows))
            copied = [p for p in out.rglob("*.png")]
            self.assertEqual(copied, [])
            self.assertEqual(len(list((tmp / "input").glob("*.png"))), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
