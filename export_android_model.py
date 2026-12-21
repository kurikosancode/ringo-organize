#!/usr/bin/env python3
"""Export the phone model bundle: CLIP image tower (ONNX) + V7 blend data.

Exports openai/clip-vit-base-patch32's visual tower to ONNX (input
pixel_values [1,3,224,224] -> normalized 512-d embedding), averages the
text prompts per category, and bundles centroids + thresholds as .npz.

Run with the isolated venv python (numpy 1.26 / onnx 1.16 / ort 1.18),
e.g. `<venv>/bin/python export_android_model.py` (Linux/macOS) or
`<venv>\\Scripts\\python.exe export_android_model.py` (Windows).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "android" / "app" / "src" / "main" / "assets"


class ImageTower(torch.nn.Module):
    """Visual tower wrapper returning the normalized embedding directly."""

    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model

    def forward(self, pixel_values):
        feats = self.clip.get_image_features(pixel_values=pixel_values)
        # transformers v5: pooler_output is the projected embedding.
        if hasattr(feats, "pooler_output"):
            feats = feats.pooler_output
        return feats / feats.norm(dim=-1, keepdim=True)


def main() -> int:
    from classifier import ClipClassifier
    from organize import load_config

    config = load_config(PROJECT_DIR / "config.yaml")
    clf = ClipClassifier(config)
    tower = ImageTower(clf.model).eval()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT_DIR / "clip_image_tower.onnx"
    dummy = torch.zeros(1, 3, 224, 224)
    print("exporting image tower to ONNX...")
    with torch.no_grad():
        torch.onnx.export(
            tower, dummy, str(onnx_path),
            input_names=["pixel_values"], output_names=["image_embedding"],
            dynamic_axes={"pixel_values": {0: "batch"}, "image_embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    # Category text prototypes: mean of normalized prompt embeddings, renormalized.
    categories = list(config["categories"].keys())
    logit_scale = float(clf.model.logit_scale.exp().detach())
    text_protos = []
    for cat in categories:
        prompts = config["categories"][cat]["prompts"]
        embs = np.array(clf.text_embeddings(prompts), dtype=np.float64)
        mean = embs.mean(axis=0)
        mean = mean / (np.linalg.norm(mean) + 1e-12)
        text_protos.append(mean.astype(np.float32))
    text_prototypes = np.stack(text_protos)

    # Few-shot centroids aligned to config order (Others excluded -> zeros).
    model = np.load(PROJECT_DIR / "fewshot_model_v7.npz", allow_pickle=False)
    model_classes = [str(c) for c in model["classes"]]
    centroids_src = np.array(model["centroids"], dtype=np.float32)
    centroids = np.zeros((len(categories), centroids_src.shape[1]), dtype=np.float32)
    has_centroid = np.zeros(len(categories), dtype=bool)
    for i, cat in enumerate(categories):
        if cat in model_classes:
            centroids[i] = centroids_src[model_classes.index(cat)]
            has_centroid[i] = True

    bundle = OUT_DIR / "ringo_model_bundle.npz"
    np.savez_compressed(
        bundle,
        categories=np.array(categories),
        text_prototypes=text_prototypes,
        centroids=centroids,
        has_centroid=has_centroid,
        logit_scale=np.float32(logit_scale),
        softmax_temperature=np.float32(config.get("softmax_temperature", 3.0)),
        centroid_temp=np.float32(0.05),
        blend_weight=np.float32(float(model["weight"])),
        review_threshold=np.float32(config.get("review_threshold", 0.32)),
        review_margin=np.float32(config.get("review_margin", 0.05)),
    )
    print(f"wrote {bundle} ({bundle.stat().st_size / 1024:.0f} KB)")
    meta = {
        "categories": categories,
        "model_classes": model_classes,
        "embedding_dim": int(text_prototypes.shape[1]),
        "logit_scale": logit_scale,
    }
    (OUT_DIR / "ringo_model_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print("meta:", json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
