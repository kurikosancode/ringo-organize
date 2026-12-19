"""Tests for the exported Android model bundle."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ASSETS = Path(__file__).resolve().parent.parent / "android" / "app" / "src" / "main" / "assets"


class AndroidBundleTests(unittest.TestCase):
    def test_bundle_shapes_and_categories(self):
        bundle = ASSETS / "ringo_model_bundle.npz"
        if not bundle.exists():
            self.skipTest("Android bundle not exported yet")
        data = np.load(bundle)
        cats = [str(c) for c in data["categories"]]
        self.assertEqual(cats, ["Duolingo", "Anime", "Games", "Films", "Memes",
                                "YouTube", "Facebook", "TikTok", "School/Code", "Others"])
        self.assertEqual(data["text_prototypes"].shape, (10, 512))
        self.assertEqual(data["centroids"].shape, (10, 512))
        # Others excluded from few-shot head.
        self.assertFalse(bool(data["has_centroid"][cats.index("Others")]))
        self.assertTrue(bool(data["has_centroid"][cats.index("Anime")]))

    def test_npy_headers_parse_with_correct_offsets(self):
        # Regression: the Kotlin reader once read the version bytes as the
        # header length, computing offset 7733263 > 568 for categories.npy.
        import struct
        import zipfile

        bundle = ASSETS / "ringo_model_bundle.npz"
        if not bundle.exists():
            self.skipTest("Android bundle not exported yet")
        with zipfile.ZipFile(bundle) as z:
            for name in z.namelist():
                raw = z.read(name)
                self.assertEqual(raw[0], 0x93)
                major = raw[6]
                if major == 1:
                    hlen = struct.unpack_from("<H", raw, 8)[0]
                    offset = 10 + hlen
                else:
                    hlen = struct.unpack_from("<I", raw, 8)[0]
                    offset = 12 + hlen
                self.assertLessEqual(offset, len(raw), name)
                self.assertGreater(len(raw) - offset, 0, name)

    def test_int8_model_present(self):
        model = ASSETS / "clip_image_tower_int8.onnx"
        if not model.exists():
            self.skipTest("Android ONNX model not exported yet")
        self.assertGreater(model.stat().st_size, 10_000_000)
        self.assertLess(model.stat().st_size, 200_000_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
