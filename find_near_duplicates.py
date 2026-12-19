#!/usr/bin/env python3
"""Find near-duplicate screenshots via cached CLIP embeddings.

Burst shots, re-saved memes, and cropped variants usually aren't exact
hash duplicates — but their embeddings sit at cosine >0.95. This writes
near_duplicates.csv (groups of mutually similar files) for your review.
It never deletes or moves anything.

    python find_near_duplicates.py sorted_v2
    python find_near_duplicates.py sorted_v2 --threshold 0.92
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from embeddings import load_cache
from organize import collect_images, file_hash, load_config
from train_fewshot import normalize_rows


def cluster_near_duplicates(embeddings: np.ndarray, threshold: float):
    """Union-find clusters of rows with cosine similarity >= threshold.

    Returns (groups, pairs): groups is a list of index lists (size >= 2,
    sorted by filename order of first member); pairs is a list of
    (i, j, cosine) for i < j within threshold.
    """
    n = len(embeddings)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    sims = embeddings @ embeddings.T
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if sims[i, j] >= threshold:
                union(i, j)
                pairs.append((i, j, float(sims[i, j])))

    members: dict[int, list[int]] = {}
    for i in range(n):
        members.setdefault(find(i), []).append(i)
    groups = [sorted(m) for m in members.values() if len(m) >= 2]
    groups.sort(key=lambda m: m[0])
    return groups, pairs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", default="sorted_v2", nargs="?")
    parser.add_argument("-o", "--output", default="near_duplicates.csv")
    parser.add_argument("--embeddings", default="embeddings_cache.npz")
    parser.add_argument("--config", default=None)
    parser.add_argument("--threshold", type=float, default=0.95,
                        help="Cosine similarity threshold (default 0.95)")
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent
    config = load_config(Path(args.config) if args.config
                         else script_dir / "config.yaml")
    extensions = {e.lower() for e in config.get("image_extensions", [".png", ".jpg"])}
    emb_cache = load_cache(Path(args.embeddings))
    if not emb_cache:
        print(f"error: no embeddings in {args.embeddings}", file=sys.stderr)
        return 2

    paths = collect_images(Path(args.input), extensions)
    names, vectors = [], []
    for path in paths:
        digest = file_hash(path)
        if digest in emb_cache:
            names.append(path.name)
            vectors.append(emb_cache[digest])
    if not vectors:
        print("error: no input images found in embedding cache", file=sys.stderr)
        return 2
    x = normalize_rows(np.array(vectors, dtype=np.float64))
    print(f"{len(names)} images, threshold={args.threshold}")

    groups, pairs = cluster_near_duplicates(x, args.threshold)
    redundant = sum(len(g) - 1 for g in groups)
    print(f"{len(groups)} near-duplicate groups; {redundant} potentially "
          f"redundant files (keep 1 per group = {redundant} candidates to delete)")
    print(f"similar pairs: {len(pairs)}")

    pair_cos = {(i, j): c for i, j, c in pairs}
    with open(args.output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["group_id", "filename", "group_size", "best_match_cosine"])
        for gid, group in enumerate(groups, start=1):
            for i in group:
                best = max(
                    (pair_cos.get((min(i, j), max(i, j)), 0.0) for j in group if j != i),
                    default=0.0)
                writer.writerow([gid, names[i], len(group), f"{best:.3f}"])
    print(f"wrote {args.output} — review groups there, then delete extras yourself.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
