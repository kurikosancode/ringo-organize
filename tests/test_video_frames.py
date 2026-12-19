"""Tests for video frame helpers (pure logic)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from video_frames import frame_times, majority_label, re_duration  # noqa: E402


class FrameTimesTests(unittest.TestCase):
    def test_ten_fifty_ninety_percent(self):
        times = frame_times(100.0)
        self.assertEqual(len(times), 3)
        self.assertAlmostEqual(times[0], 10.0)
        self.assertAlmostEqual(times[1], 50.0)
        self.assertAlmostEqual(times[2], 90.0)

    def test_zero_duration(self):
        self.assertEqual(frame_times(0), [0.0])


class MajorityLabelTests(unittest.TestCase):
    def test_majority_wins(self):
        self.assertEqual(majority_label(["Anime", "Memes", "Anime"]), "Anime")

    def test_tie_breaks_to_first_frame(self):
        self.assertEqual(majority_label(["TikTok", "YouTube", "Anime"]), "TikTok")

    def test_empty_defaults_others(self):
        self.assertEqual(majority_label([]), "Others")


class DurationParseTests(unittest.TestCase):
    def test_ffmpeg_duration(self):
        stderr = "  Duration: 00:01:23.45, start: 0.000000"
        self.assertAlmostEqual(re_duration(stderr), 83.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
