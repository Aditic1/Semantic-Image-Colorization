import torch
import clip
import numpy as np
from PIL import Image
from tqdm import tqdm

from config import device
from backend.utils.dataset import get_val_paths

CATEGORIES = ["animals", "people", "food", "outdoor scenery", "indoor scene", "vehicles", "sports"]

# Shorter display names for frontend
CATEGORY_LABELS = {
    "animals": "Animals",
    "people": "People",
    "food": "Food",
    "outdoor scenery": "Outdoor",
    "indoor scene": "Indoor",
    "vehicles": "Vehicles",
    "sports": "Sports",
}

_category_index = None  # { category_name: [path, path, ...] }
_clip_model = None
_clip_preprocess = None


def get_clip():
    global _clip_model, _clip_preprocess
    if _clip_model is None:
        _clip_model, _clip_preprocess = clip.load("ViT-B/32", device=device)
        _clip_model.eval()
    return _clip_model, _clip_preprocess


def build_category_index():
    global _category_index
    if _category_index is not None:
        return

    print("Building category index using CLIP...")
    clip_model, clip_preprocess = get_clip()

    # Encode category text prompts
    text_prompts = [f"a photo of {c}" for c in CATEGORIES]
    text_tokens = clip.tokenize(text_prompts).to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens).float()
        text_features /= text_features.norm(dim=-1, keepdim=True)

    val_paths = get_val_paths()
    index = {cat: [] for cat in CATEGORIES}

    for path in tqdm(val_paths, desc="Classifying val images"):
        try:
            img = clip_preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                img_features = clip_model.encode_image(img).float()
                img_features /= img_features.norm(dim=-1, keepdim=True)
                similarities = (img_features @ text_features.T).squeeze(0)
                best = CATEGORIES[similarities.argmax().item()]
            index[best].append(path)
        except Exception:
            continue

    _category_index = index

    # Print summary
    for cat, paths in index.items():
        print(f"  {cat}: {len(paths)} images")

    print("Category index built.")


def get_paths_for_category(category: str):
    if _category_index is None:
        build_category_index()
    return _category_index.get(category, [])


def get_all_categories():
    return CATEGORIES