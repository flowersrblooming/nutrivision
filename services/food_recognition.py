"""Food image recognition using Zero-Shot CLIP across all Indian & global foods in the CSV."""

from typing import Dict, List, Optional, Tuple

import streamlit as st
import torch
from PIL import Image

from services.nutrition_lookup import get_all_foods, load_nutrition_db

MODEL_ID = "openai/clip-vit-base-patch32"


@st.cache_resource(show_spinner="Loading CLIP food recognition model (first run only)...")
def load_food_classifier():
    """Load and cache CLIPModel and CLIPProcessor on CPU."""
    try:
        from transformers import CLIPModel, CLIPProcessor

        processor = CLIPProcessor.from_pretrained(MODEL_ID)
        model = CLIPModel.from_pretrained(MODEL_ID)
        model.eval()
        return (model, processor), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


@st.cache_resource
def _get_cached_text_features(food_keys_tuple: Tuple[str, ...]):
    """Encode candidate food prompts once and cache normalized text embeddings."""
    bundle, load_error = load_food_classifier()
    if bundle is None:
        return None, load_error

    model, processor = bundle
    prompts = [f"a close-up food photo of {key.replace('_', ' ').strip()}" for key in food_keys_tuple]
    inputs = processor(text=prompts, return_tensors="pt", padding=True)
    with torch.no_grad():
        text_outputs = model.get_text_features(**inputs)
        if not isinstance(text_outputs, torch.Tensor):
            text_outputs = text_outputs.pooler_output
        text_features = text_outputs / text_outputs.norm(dim=-1, keepdim=True)
    return text_features, None


def _get_candidate_foods(candidate_foods: Optional[List[str]] = None) -> List[str]:
    """Return food keys to score against."""
    if candidate_foods:
        return candidate_foods
    return get_all_foods(load_nutrition_db())


def _score_images(
    images: List[Image.Image],
    food_keys: List[str],
) -> Tuple[Optional[torch.Tensor], Optional[str]]:
    """Compute CLIP softmax probabilities for a batch of PIL Images against food_keys."""
    bundle, load_error = load_food_classifier()
    if bundle is None:
        return None, f"Model failed to load ({MODEL_ID}): {load_error}"

    text_features, text_err = _get_cached_text_features(tuple(food_keys))
    if text_features is None:
        return None, f"Text encoding failed ({MODEL_ID}): {text_err}"

    model, processor = bundle
    rgb_images = [img.convert("RGB") for img in images]
    img_inputs = processor(images=rgb_images, return_tensors="pt")
    with torch.no_grad():
        img_outputs = model.get_image_features(**img_inputs)
        if not isinstance(img_outputs, torch.Tensor):
            img_outputs = img_outputs.pooler_output
        img_features = img_outputs / img_outputs.norm(dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp()
        logits = logit_scale * (img_features @ text_features.T)
        probs = logits.softmax(dim=-1)
    return probs, None


def predict_food(
    image: Image.Image,
    top_k: int = 3,
    candidate_foods: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, object]], Optional[str]]:
    """Run top-k zero-shot food classification on a PIL Image against all CSV foods."""
    try:
        food_keys = _get_candidate_foods(candidate_foods)
        probs, err = _score_images([image], food_keys)
        if err or probs is None:
            return [], err

        top_probs, top_indices = probs[0].topk(min(top_k, len(food_keys)))
        results: List[Dict[str, object]] = []
        for score_t, idx_t in zip(top_probs, top_indices):
            food_key = food_keys[int(idx_t)]
            results.append(
                {
                    "label": food_key,
                    "display_name": food_key.replace("_", " ").title(),
                    "score": round(float(score_t), 4),
                }
            )
        return results, None
    except Exception as exc:  # noqa: BLE001
        return [], f"Prediction failed: {exc}"


def _extract_plate_regions(image: Image.Image) -> List[Tuple[str, Image.Image]]:
    """Split a plate image into Full Plate + overlapping 3x3 grid for multi-item thali/plate detection."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if w < 60 or h < 60:
        return [("Full Plate", rgb)]

    regions: List[Tuple[str, Image.Image]] = [("Full Plate", rgb)]
    row_names = ["Top", "Mid", "Bottom"]
    col_names = ["Left", "Center", "Right"]

    # Overlapping 3x3 tiles (each tile covers ~44% width/height with 6% overlap)
    xs = [(0.0, 0.44), (0.28, 0.72), (0.56, 1.0)]
    ys = [(0.0, 0.44), (0.28, 0.72), (0.56, 1.0)]

    for r_name, (y0, y1) in zip(row_names, ys):
        for c_name, (x0, x1) in zip(col_names, xs):
            box = (int(w * x0), int(h * y0), int(w * x1), int(h * y1))
            regions.append((f"{r_name}-{c_name}", rgb.crop(box)))

    return regions


def predict_plate_items(
    image: Image.Image,
    max_items: int = 8,
    min_confidence: float = 0.08,
    candidate_foods: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, object]], Optional[str]]:
    """Detect all distinct Indian & global food items from a single plate/thali photo."""
    try:
        food_keys = _get_candidate_foods(candidate_foods)
        regions = _extract_plate_regions(image)
        region_names = [name for name, _ in regions]
        region_crops = [crop for _, crop in regions]

        probs, err = _score_images(region_crops, food_keys)
        if err or probs is None:
            return [], err

        best_by_label: Dict[str, Dict[str, object]] = {}
        for r_idx, region_name in enumerate(region_names):
            top_probs, top_indices = probs[r_idx].topk(min(2, len(food_keys)))
            for score_t, idx_t in zip(top_probs, top_indices):
                food_key = food_keys[int(idx_t)]
                score = float(score_t)
                existing = best_by_label.get(food_key)
                if existing is None or score > float(existing["score"]):
                    best_by_label[food_key] = {
                        "label": food_key,
                        "display_name": food_key.replace("_", " ").title(),
                        "score": round(score, 4),
                        "region": region_name,
                    }

        ranked = sorted(best_by_label.values(), key=lambda x: float(x["score"]), reverse=True)
        confident = [item for item in ranked if float(item["score"]) >= min_confidence]
        results = confident[:max_items] if len(confident) >= 3 else ranked[:max_items]
        return results, None
    except Exception as exc:  # noqa: BLE001
        return [], f"Multi-item prediction failed: {exc}"
