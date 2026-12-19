"""Tests for V3 pure helpers (embeddings math, folds, fusion heads).

Run with either:
    python -m pytest tests -q
    python tests/test_v3.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classify_v3 import collect_trash_hashes  # noqa: E402
from classifier import ClipClassifier  # noqa: E402
from find_near_duplicates import cluster_near_duplicates  # noqa: E402
from train_fewshot import (centroid_probs, knn_probs, macro_f1,  # noqa: E402
                           normalize_rows, stratified_folds)


def synthetic(seed=0):
    """Two well-separated classes in 8-d, 20 points each."""
    rng = np.random.RandomState(seed)
    a = rng.randn(20, 8) * 0.1 + np.array([1.0] + [0.0] * 7)
    b = rng.randn(20, 8) * 0.1 + np.array([0.0, 1.0] + [0.0] * 6)
    x = normalize_rows(np.vstack([a, b]))
    y = np.array([0] * 20 + [1] * 20)
    return x, y


class HeadTests(unittest.TestCase):
    def test_centroid_separates_classes(self):
        x, y = synthetic()
        probs, _centroids = centroid_probs(x[:30], y[:30], x[30:], 2)
        pred = probs.argmax(axis=1)
        self.assertEqual(float((pred == y[30:]).mean()), 1.0)

    def test_knn_separates_classes(self):
        x, y = synthetic()
        probs = knn_probs(x[:30], y[:30], x[30:], 2, k=5)
        pred = probs.argmax(axis=1)
        self.assertEqual(float((pred == y[30:]).mean()), 1.0)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))

    def test_macro_f1_perfect_and_half(self):
        y = np.array([0, 0, 1, 1])
        perfect, _ = macro_f1(y, y, 2)
        self.assertEqual(perfect, 1.0)
        half, _ = macro_f1(y, np.array([0, 1, 1, 0]), 2)
        self.assertAlmostEqual(half, 0.5)


class FoldTests(unittest.TestCase):
    def test_stratified_folds_are_balanced_and_disjoint(self):
        _x, y = synthetic()
        folds = list(stratified_folds(y, 5, seed=42))
        self.assertEqual(len(folds), 5)
        for train_idx, test_idx in folds:
            self.assertEqual(set(train_idx) & set(test_idx), set())
            # 40 points / 5 folds = 8 test points, 4 per class
            self.assertEqual(len(test_idx), 8)
            self.assertEqual(int((y[test_idx] == 0).sum()), 4)
            self.assertEqual(int((y[test_idx] == 1).sum()), 4)
        all_test = np.concatenate([t for _tr, t in folds])
        self.assertEqual(sorted(all_test.tolist()), list(range(40)))


class EmbeddingTensorTests(unittest.TestCase):
    def test_pooler_output_extracted(self):
        class FakeOutput:
            pooler_output = "tensor-here"
        self.assertEqual(
            ClipClassifier._embedding_tensor(FakeOutput()), "tensor-here")

    def test_plain_tensor_passthrough(self):
        sentinel = object()
        self.assertIs(ClipClassifier._embedding_tensor(sentinel), sentinel)


class NearDuplicateTests(unittest.TestCase):
    def test_clusters_identical_and_near_identical(self):
        base = normalize_rows(np.array([[1.0, 0.0], [0.0, 1.0]]))
        near = normalize_rows(np.array([[0.99, 0.14]]))
        far = normalize_rows(np.array([[0.0, 1.0]]))
        x = np.vstack([base, near, far])
        groups, pairs = cluster_near_duplicates(x, threshold=0.95)
        grouped = [sorted(g) for g in groups]
        self.assertIn([0, 2], grouped)  # near copy of vector 0
        self.assertTrue(any(1 in g for g in groups))  # exact dup pair also at 1.0? no:
        # vectors 1 and 3 are identical (0,1) -> same group
        self.assertIn([1, 3], grouped)
        self.assertTrue(all(c >= 0.95 for _i, _j, c in pairs))


class TrashHashTests(unittest.TestCase):
    def test_collects_hashes_of_marked_files(self):
        import tempfile
        from organize import file_hash
        with tempfile.TemporaryDirectory() as td:
            trash = Path(td)
            (trash / "junk1.png").write_bytes(b"junk-one")
            (trash / "junk2.jpg").write_bytes(b"junk-two")
            (trash / "notes.txt").write_text("not an image")
            hashes = collect_trash_hashes(trash, {".png", ".jpg"})
            self.assertEqual(len(hashes), 2)
            self.assertIn(file_hash(trash / "junk1.png"), hashes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
