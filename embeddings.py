#!/usr/bin/env python3
"""Extract and cache CLIP image embeddings for a folder of screenshots.

One pass (~30-40 min for ~2.4k full-size screenshots) produces a
hash-keyed .npz that makes everything downstream fast:
- new prompts/categories/thresholds recompute scores in seconds
- few-shot training/eval without re-running the image model

Examples:
    python embeddings.py sorted_v2 -o embeddings_cache.npz
    python embeddings.py labeled -o embeddings_cache.npz   # backfill new files
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from classifier import ClipClassifier
from organize import collect_images, file_hash, load_config


def load_cache(path: Path) -> dict[str, np.ndarray]:
    if path.exists():
        data = np.load(path, allow_pickle=False)
        hashes = [str(h) for h in data["hashes"]]
        embs = data["embeddings"].astype(np.float32)
        return {h: embs[i] for i, h in enumerate(hashes)}
    return {}


def save_cache(path: Path, cache: dict[str, np.ndarray]) -> None:
    hashes = np.array(sorted(cache.keys()))
    embs = np.stack([cache[h] for h in hashes]).astype(np.float32)
    np.savez_compressed(path, hashes=hashes, embeddings=embs)
    print(f"cache: {path} ({len(hashes)} embeddings, {embs.shape[1]}-dim)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="Folder of images (searched recursively)")
    parser.add_argument("-o", "--output", default="embeddings_cache.npz")
    parser.add_argument("--config", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    input_dir = Path(args.input)
    if not input_dir.is_dir():
        print(f"error: input folder not found: {input_dir}", file=sys.stderr)
        return 2
    script_dir = Path(__file__).resolve().parent
    config = load_config(Path(args.config) if args.config
                         else script_dir / "config.yaml")
    extensions = {e.lower() for e in config.get("image_extensions", [".png", ".jpg"])}
    images = collect_images(input_dir, extensions)
    if args.limit:
        images = images[:args.limit]

    out_path = Path(args.output)
    cache = load_cache(out_path)
    print(f"found {len(images)} images; {len(cache)} already cached")

    pending: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def _safe_hash(p):
        try:
            return file_hash(p)
        except OSError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        digests = list(pool.map(_safe_hash, images))
    for path, digest in zip(images, digests):
        if digest is None:
            print(f"warning: skipping unreadable {path}", file=sys.stderr)
            continue
        if digest in cache or digest in seen:
            continue
        seen.add(digest)
        pending.append((path, digest))
    print(f"{len(pending)} new images to embed")
    if not pending:
        return 0

    print(f"Loading CLIP model ({config.get('model', ClipClassifier.MODEL_NAME)})...")
    clf = ClipClassifier(config)

    from PIL import Image
    try:
        from tqdm import tqdm
        progress = tqdm(total=len(pending), desc="Embedding", unit="img")
    except ImportError:  # pragma: no cover
        progress = None

    for batch_no, start in enumerate(
            range(0, len(pending), args.batch_size), start=1):
        batch = pending[start:start + args.batch_size]
        batch_images, batch_ok = [], []
        for path, digest in batch:
            try:
                with Image.open(path) as im:
                    batch_images.append(im.convert("RGB").copy())
                batch_ok.append((path, digest))
            except Exception as exc:
                print(f"warning: skipping unreadable {path}: {exc}", file=sys.stderr)
        if batch_images:
            embeddings = clf.image_embeddings_batch(batch_images)
            for (_path, digest), emb in zip(batch_ok, embeddings):
                cache[digest] = np.array(emb, dtype=np.float32)
        # Periodically persist so an interrupted embedding run resumes
        # instead of losing every batch processed so far.
        if batch_no % 10 == 0:
            save_cache(out_path, cache)
        if progress:
            progress.update(len(batch))
        elif start % (args.batch_size * 10) == 0:
            print(f"  {min(start + args.batch_size, len(pending))}/{len(pending)}")

    if progress:
        progress.close()
    save_cache(out_path, cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
