"""Image classification: CLIP zero-shot scores + optional OCR keyword bonus.

Raw signals (CLIP probabilities per category, OCR text) are kept separate
from the final decision so thresholds/keywords in config.yaml can be tuned
and re-applied without re-running the (expensive) model. See `decide()`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Decision:
    label: str          # predicted category (even when sent to _Review)
    folder: str         # destination folder name ("_Review" when unsure)
    confidence: float   # fused probability of the top category
    margin: float       # top1 - top2 fused probability
    scores: dict        # fused probability per category
    clip_scores: dict   # raw CLIP probability per category
    ocr_text: str
    reason: str


def ocr_bonuses(ocr_text: str, config: dict) -> dict:
    """Probability bonus per category from OCR keyword hits (capped)."""
    text = (ocr_text or "").lower()
    bonuses = {}
    per_hit = float(config.get("ocr_bonus_per_hit", 0.05))
    cap = float(config.get("ocr_bonus_cap", 0.15))
    for category, cat_cfg in config["categories"].items():
        hits = sum(1 for kw in cat_cfg.get("ocr_keywords", []) if kw.lower() in text)
        bonuses[category] = min(hits * per_hit, cap)
    return bonuses


def decide(clip_scores: dict, ocr_text: str, config: dict,
           ocr_features: dict | None = None) -> Decision:
    """Fuse CLIP + OCR signals and apply the confidence gate.

    Unsure results (low top probability or small margin over runner-up)
    go to the ``_Review`` folder instead of being silently misfiled.
    ``ocr_features`` carries positional signals from OCR — notably large
    caption text at the top/bottom edges, the classic meme-macro format
    that CLIP underweights when a character dominates the image.
    """
    bonuses = ocr_bonuses(ocr_text, config)
    feats = ocr_features or {}
    if feats.get("top_caption") and feats.get("bottom_caption"):
        bonuses["Memes"] = bonuses.get("Memes", 0.0) + float(
            config.get("meme_caption_bonus", 0.20))
    elif feats.get("top_caption") or feats.get("bottom_caption"):
        bonuses["Memes"] = bonuses.get("Memes", 0.0) + float(
            config.get("meme_single_caption_bonus", 0.08))
    fused_raw = {cat: float(clip_scores.get(cat, 0.0)) + bonuses.get(cat, 0.0)
                 for cat in config["categories"]}
    total = sum(fused_raw.values()) or 1.0
    fused = {cat: v / total for cat, v in fused_raw.items()}

    ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_prob = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top_prob - runner_up

    threshold = float(config.get("review_threshold", 0.35))
    min_margin = float(config.get("review_margin", 0.08))

    if top_prob < threshold:
        folder, reason = "_Review", f"low confidence ({top_prob:.2f} < {threshold:.2f})"
    elif margin < min_margin:
        folder, reason = "_Review", f"ambiguous (margin {margin:.2f} < {min_margin:.2f})"
    else:
        folder = config["categories"][top_label].get("folder", top_label)
        reason = "confident"

    return Decision(
        label=top_label,
        folder=folder,
        confidence=top_prob,
        margin=margin,
        scores=fused,
        clip_scores=dict(clip_scores),
        ocr_text=ocr_text or "",
        reason=reason,
    )


class ClipClassifier:
    """CLIP zero-shot classifier backed by transformers + torch (CPU ok)."""

    MODEL_NAME = "openai/clip-vit-base-patch32"

    def __init__(self, config: dict, model_name: str | None = None):
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError(
                "CLIP backend needs torch + transformers. Install with:\n"
                "  python -m pip install -r requirements.txt"
            ) from exc

        self._torch = torch
        self.config = config
        self.model_name = model_name or config.get("model") or self.MODEL_NAME
        # Temperature-calibrate the softmax: raw CLIP logits (~100x cosine
        # similarity) saturate probabilities, making confidence gates useless.
        self._temperature = float(config.get("softmax_temperature", 1.0))
        self.model = CLIPModel.from_pretrained(self.model_name)
        self.model.eval()
        self.processor = CLIPProcessor.from_pretrained(self.model_name)

        # Flatten prompts; per-category logits are averaged from these.
        # NOTE: we deliberately use the full model forward
        # (``logits_per_image``) rather than ``get_text_features`` /
        # ``get_image_features`` — their return type changed in
        # transformers v5 (raw encoder output, pre-projection), while
        # ``logits_per_image`` is stable across versions.
        self.categories = list(config["categories"].keys())
        self._prompts, self._prompt_category = [], []
        for cat in self.categories:
            for prompt in config["categories"][cat]["prompts"]:
                self._prompts.append(prompt)
                self._prompt_category.append(cat)

    @staticmethod
    def _embedding_tensor(output):
        """Extract projected embeddings across transformers versions.

        v5: get_*_features returns BaseModelOutputWithPooling whose
        ``pooler_output`` IS the projected embedding (verified against
        ``logits_per_image``). Older versions returned a plain tensor.
        """
        if hasattr(output, "pooler_output"):
            return output.pooler_output
        for attr in ("text_embeds", "image_embeds"):
            if hasattr(output, attr):
                return getattr(output, attr)
        return output  # plain tensor (older transformers)

    def image_embeddings_batch(self, images):
        """Normalized CLIP image embeddings for a batch of PIL images."""
        torch = self._torch
        inputs = self.processor(
            text=[""] * len(images), images=images,
            return_tensors="pt", padding=True)
        inputs.pop("input_ids", None)
        inputs.pop("attention_mask", None)
        with torch.no_grad():
            feats = self._embedding_tensor(
                self.model.get_image_features(**inputs))
        return (feats / feats.norm(dim=-1, keepdim=True)).tolist()

    def text_embeddings(self, prompts: list[str]):
        """Normalized CLIP text embeddings for the given prompts."""
        torch = self._torch
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            feats = self._embedding_tensor(
                self.model.get_text_features(**inputs))
        return (feats / feats.norm(dim=-1, keepdim=True)).tolist()

    def clip_scores_batch(self, images) -> list[dict]:
        """Probabilities per category for a batch of PIL images."""
        torch = self._torch
        inputs = self.processor(text=self._prompts, images=images,
                                return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = self.model(**inputs).logits_per_image

        results = []
        for row in logits:
            per_cat = {}
            for cat in self.categories:
                idx = [i for i, c in enumerate(self._prompt_category) if c == cat]
                per_cat[cat] = float(row[idx].mean().item())
            # Softmax over category-mean logits, temperature-calibrated.
            vals = torch.tensor([per_cat[c] for c in self.categories]) / self._temperature
            probs = torch.softmax(vals, dim=0).tolist()
            results.append({c: float(p) for c, p in zip(self.categories, probs)})
        return results


class MockClassifier:
    """Deterministic stand-in for tests/demo when torch isn't installed.

    Extracts a category hint from the filename, e.g.
    ``screenshot_duolingo_001.png`` -> Duolingo with high confidence;
    ``screenshot_001.png`` -> low-confidence scores (lands in _Review).
    NOT used by default — production runs use CLIP.
    """

    def __init__(self, config: dict):
        self.config = config
        self._hints = {}
        for cat, cat_cfg in config["categories"].items():
            self._hints[cat.lower().replace(" ", "")] = cat
            self._hints[cat.lower().replace(" ", "_")] = cat
            for kw in cat_cfg.get("ocr_keywords", []):
                self._hints[kw.lower()] = cat
        self._hints.update({
            "anime": "Anime", "meme": "Memes", "memes": "Memes",
            "mlbb": "Games", "mobilelegends": "Games",
            "mobile_legends": "Games", "games": "Games", "game": "Games",
            "duo": "Duolingo",
        })

    def clip_scores_for_name(self, filename: str) -> dict:
        name = re.sub(r"[^a-z_]", "", filename.lower())
        cats = list(self.config["categories"].keys())
        scores = {c: 0.05 for c in cats}
        for hint, cat in self._hints.items():
            if hint in name and cat in scores:
                scores[cat] = 0.80
                break
        total = sum(scores.values())
        return {c: v / total for c, v in scores.items()}


class OptionalOcr:
    """RapidOCR wrapper; silently disabled if the package is unavailable.

    Besides joined text, ``extract_features`` reports positional caption
    signals: large mostly-uppercase text in the top/bottom 20% of the
    image (classic meme-macro layout).
    """

    def __init__(self, engine=None):
        self._engine = engine
        self.available = engine is not None
        if engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._engine = RapidOCR()
                self.available = True
            except Exception:
                pass  # CLIP alone still works; OCR is a bonus signal.

    def extract(self, image_path: str) -> str:
        return self.extract_features(image_path)[0]

    def extract_features(self, image_path) -> tuple[str, dict]:
        if not self.available:
            return "", {}
        try:
            result, _elapsed = self._engine(str(image_path))
        except Exception:
            return "", {}
        if not result:
            return "", {"top_caption": False, "bottom_caption": False}

        width = height = None
        try:
            from PIL import Image
            with Image.open(image_path) as im:
                width, height = im.size
        except Exception:
            pass
        if not width:  # infer from box coordinates
            width = max(p[0] for item in result for p in item[0]) or 1
            height = max(p[1] for item in result for p in item[0]) or 1

        top_caption = bottom_caption = False
        for box, text, _prob in result:
            text = str(text)
            ys = [p[1] for p in box]
            y_center = ((min(ys) + max(ys)) / 2) / height
            height_ratio = (max(ys) - min(ys)) / height
            alpha = [c for c in text if c.isalpha()]
            upper_ratio = (sum(c.isupper() for c in alpha) / len(alpha)
                           if alpha else 0.0)
            if height_ratio < 0.03 or upper_ratio < 0.6 or len(alpha) < 3:
                continue
            if y_center < 0.20:
                top_caption = True
            elif y_center > 0.80:
                bottom_caption = True

        text_all = " ".join(str(item[1]) for item in result)
        return text_all, {"top_caption": top_caption,
                          "bottom_caption": bottom_caption}
