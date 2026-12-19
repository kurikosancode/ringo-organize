#!/usr/bin/env python3
"""Train + honestly evaluate few-shot classifiers on your labeled set.

Compares, out-of-fold on YOUR labels:
  zero-shot CLIP prompts  vs  centroid / kNN / logistic-regression heads
  on cached CLIP embeddings  vs  blends of zero-shot + few-shot.
Only the best macro-F1 method is saved (fewshot_model.npz) for
classify_v3.py. No method is shipped on faith.

Prereqs: labeled/<Category>/ filled (see label_pool instructions), and
embeddings for those files (python embeddings.py labeled).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from classifier import ClipClassifier
from embeddings import load_cache
from organize import collect_images, file_hash, load_config

CENTROID_TEMP = 0.05  # cosine -> probs temperature for centroid head


# --------------------------------------------------------------- pure fns
def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def stratified_folds(y: np.ndarray, n_splits: int, seed: int = 42):
    """Yield (train_idx, test_idx) with per-class round-robin folds."""
    rng = np.random.RandomState(seed)
    fold_of = np.empty(len(y), dtype=int)
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % n_splits
    for fold in range(n_splits):
        test = np.where(fold_of == fold)[0]
        train = np.where(fold_of != fold)[0]
        yield train, test


def centroid_probs(x_train, y_train, x_test, n_classes):
    centroids = np.zeros((n_classes, x_train.shape[1]))
    for c in range(n_classes):
        members = x_train[y_train == c]
        if len(members):
            centroids[c] = members.mean(axis=0)
    centroids = normalize_rows(centroids)
    return softmax((x_test @ centroids.T) / CENTROID_TEMP), centroids


def knn_probs(x_train, y_train, x_test, n_classes, k: int = 5):
    sims = x_test @ x_train.T
    probs = np.zeros((len(x_test), n_classes))
    topk = np.argsort(-sims, axis=1)[:, :k]
    for i, neighbors in enumerate(topk):
        weights = np.clip(sims[i, neighbors], 0.0, None) + 1e-6
        for j, w in zip(neighbors, weights):
            probs[i, y_train[j]] += w
    return probs / probs.sum(axis=1, keepdims=True)


def align_proba(proba, source_classes, n_classes):
    out = np.zeros((len(proba), n_classes))
    for j, cls in enumerate(source_classes):
        out[:, int(cls)] = proba[:, j]
    return out


def lr_probs(x_train, y_train, x_test, n_classes):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=1.0, max_iter=2000)
    clf.fit(x_train, y_train)
    return align_proba(clf.predict_proba(x_test), clf.classes_, n_classes), clf


def macro_f1(y_true, y_pred, n_classes):
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall)
                   if precision + recall else 0.0)
    return float(np.mean(f1s)), f1s


def per_class_prf(y_true, y_pred, n_classes):
    result = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        result.append((precision, recall, f1))
    return result


# ------------------------------------------------------------- zero-shot
def zero_shot_probs(x: np.ndarray, clf: ClipClassifier, config: dict,
                    class_names: list[str]) -> np.ndarray:
    """Prompt-mean CLIP probs (same math as organize.py) from embeddings."""
    prompts, prompt_cat = [], []
    for cat in class_names:
        for prompt in config["categories"][cat]["prompts"]:
            prompts.append(prompt)
            prompt_cat.append(class_names.index(cat))
    text_embs = np.array(clf.text_embeddings(prompts))
    scale = float(clf.model.logit_scale.exp().detach())
    temperature = float(config.get("softmax_temperature", 1.0))
    logits = scale * (x @ text_embs.T)
    cat_logits = np.zeros((len(x), len(class_names)))
    for c in range(len(class_names)):
        cols = [i for i, pc in enumerate(prompt_cat) if pc == c]
        cat_logits[:, c] = logits[:, cols].mean(axis=1)
    return softmax(cat_logits / temperature)


# ------------------------------------------------------------------ main
# Label-folder aliases merged into a config category (v5 Games merge).
LABEL_ALIASES = {"Games": ["Mobile Legends", "Other Games"]}


def build_dataset(labeled_dir: Path, config: dict, emb_cache: dict):
    extensions = {e.lower() for e in config.get("image_extensions", [".png", ".jpg"])}
    class_names, vectors, labels, missing = [], [], [], []
    seen_hashes: dict = {}
    present = []
    for cat, cat_cfg in config["categories"].items():
        folders = [labeled_dir / cat_cfg.get("folder", cat)]
        for alias in LABEL_ALIASES.get(cat, []):
            folders.append(labeled_dir / alias)
        files = []
        for folder in folders:
            if folder.is_dir():
                files.extend(collect_images(folder, extensions))
        if not files:
            continue
        got = 0
        for path in files:
            digest = file_hash(path)
            if digest in seen_hashes:  # same image labeled in 2 folders: count once
                print(f"warning: duplicate label skipped: {path} "
                      f"(already counted as {seen_hashes[digest]})",
                      file=sys.stderr)
                continue
            if digest in emb_cache:
                seen_hashes[digest] = cat
                vectors.append(emb_cache[digest])
                labels.append(cat)
                got += 1
            else:
                missing.append(str(path))
        if got:
            present.append(cat)
            print(f"  {cat}: {got} labeled embeddings")
    if missing:
        print(f"warning: {len(missing)} labeled files have no embedding yet "
              f"(run: python embeddings.py {labeled_dir})", file=sys.stderr)
    class_to_idx = {c: i for i, c in enumerate(present)}
    y = np.array([class_to_idx[c] for c in labels])
    x = normalize_rows(np.array(vectors, dtype=np.float64))
    return x, y, present


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labeled", default="labeled")
    parser.add_argument("--embeddings", default="embeddings_cache.npz")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default="fewshot_model.npz")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-others", action="store_true",
                        help="Exclude the residual Others class from the "
                             "few-shot head (recommended from V6 on)")
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent
    config = load_config(Path(args.config) if args.config
                         else script_dir / "config.yaml")
    emb_cache = load_cache(Path(args.embeddings))
    if not emb_cache:
        print(f"error: no embeddings in {args.embeddings} — run embeddings.py first",
              file=sys.stderr)
        return 2

    # "Others" is a residual class, not a visual one: its centroid absorbs
    # everything and destroys margins. Exclude it from the few-shot head;
    # it remains available via the zero-shot blend at classify time.
    FEWSHOT_EXCLUDE = {"Others"} if args.exclude_others else set()

    print("building dataset from labeled/ …")
    x, y, class_names = build_dataset(Path(args.labeled), config, emb_cache)
    if FEWSHOT_EXCLUDE:
        keep = np.array([class_names[c] not in FEWSHOT_EXCLUDE for c in y])
        old_names = list(class_names)
        remap = {old_names.index(c): new for new, c in enumerate(
            [c for c in old_names if c not in FEWSHOT_EXCLUDE])}
        class_names = [c for c in old_names if c not in FEWSHOT_EXCLUDE]
        y = np.array([remap[int(c)] for c in y[keep]])
        x = x[keep]
        print(f"excluded from few-shot head: {sorted(FEWSHOT_EXCLUDE)} "
              f"({int((~keep).sum())} files); kept {len(x)}")
    n_classes = len(class_names)
    if n_classes < 2 or len(x) < 2 * n_classes:
        print("error: need labeled examples in at least 2 categories "
              f"(got {n_classes} categories, {len(x)} files). See label_pool/.",
              file=sys.stderr)
        return 2
    counts = {class_names[c]: int((y == c).sum()) for c in range(n_classes)}
    print(f"dataset: {len(x)} files, counts={counts}")
    n_splits = min(args.folds, min(counts.values()))
    if n_splits < 2:
        print("error: every category needs >=2 labeled files for CV.", file=sys.stderr)
        return 2

    print(f"loading CLIP for zero-shot baseline ({config.get('model', '')})…")
    clf = ClipClassifier(config)
    zero_probs = zero_shot_probs(x, clf, config, class_names)

    methods = {
        "centroid": lambda xtr, ytr, xte: centroid_probs(xtr, ytr, xte, n_classes)[0],
        "knn5": lambda xtr, ytr, xte: knn_probs(xtr, ytr, xte, n_classes),
    }
    try:
        import sklearn  # noqa: F401
        methods["logreg"] = lambda xtr, ytr, xte: lr_probs(xtr, ytr, xte, n_classes)[0]
    except ImportError:
        print("warning: scikit-learn unavailable; skipping logreg head")

    # Out-of-fold probs per method, then blend grid vs zero-shot.
    oof = {"zeroshot": zero_probs}
    for name, fn in methods.items():
        probs = np.zeros((len(x), n_classes))
        for train_idx, test_idx in stratified_folds(y, n_splits, args.seed):
            probs[test_idx] = fn(x[train_idx], y[train_idx], x[test_idx])
        oof[name] = probs

    results = []  # (macro_f1, label, base_method, weight)
    for name, probs in oof.items():
        f1, _ = macro_f1(y, probs.argmax(axis=1), n_classes)
        results.append((f1, name, name, 0.0))
    for name in methods:
        for w in (0.5, 0.7, 0.85):
            blended = w * oof[name] + (1 - w) * zero_probs
            f1, _ = macro_f1(y, blended.argmax(axis=1), n_classes)
            results.append((f1, f"blend:{name}@{w}", name, w))
    results.sort(reverse=True)

    print(f"\n{'method':22s} {'macroF1':>8s} {'accuracy':>9s}")
    for f1, label, _base, _w in results:
        base = label.split(":")[-1].split("@")[0]
        probs = oof[base]
        if "@" in label:
            w = float(label.split("@")[1])
            probs = w * probs + (1 - w) * zero_probs
        acc = float((probs.argmax(axis=1) == y).mean())
        print(f"{label:22s} {f1:8.3f} {acc:9.3f}")

    best_f1, best_label, best_method, best_w = results[0]
    print(f"\nbest: {best_label} (macroF1={best_f1:.3f})")

    if best_method == "zeroshot":
        print("zero-shot prompts win on your labels — no few-shot model "
              "saved. Improve prompts in config.yaml instead.")
        return 0

    # Held-out per-class report for the winner's blend (out-of-fold).
    best_probs = best_w * oof[best_method] + (1 - best_w) * zero_probs
    print(f"\nper-class (out-of-fold, {best_label}):")
    for c, (p, r, f) in enumerate(per_class_prf(y, best_probs.argmax(axis=1), n_classes)):
        print(f"  {class_names[c]:16s} P={p:.2f} R={r:.2f} F1={f:.2f} (n={counts[class_names[c]]})")

    # Retrain winner on all labels and save.
    saved = {
        "classes": np.array(class_names),
        "method": np.array(best_method),
        "weight": np.array(best_w),
    }
    if best_method == "centroid":
        _probs, centroids = centroid_probs(x, y, x[:1], n_classes)
        saved["centroids"] = centroids
    elif best_method == "knn5":
        saved["train_x"] = x.astype(np.float32)
        saved["train_y"] = y
    elif best_method == "logreg":
        _probs, lr = lr_probs(x, y, x[:1], n_classes)
        saved["lr_coef"] = lr.coef_
        saved["lr_intercept"] = lr.intercept_
        saved["lr_classes"] = lr.classes_
    np.savez(Path(args.out), **saved)
    print(f"\nsaved {args.out} (method={best_method}, weight={best_w})")
    print("next: python classify_v3.py   # applies it to the full library")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
