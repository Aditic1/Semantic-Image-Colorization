import io
import base64
import time
import numpy as np
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from PIL import Image
from typing import List

from backend.services.inference import colorize, get_L_pil
from backend.utils.dataset import get_random_val_images
from backend.utils.image import pil_to_ground_truth
from backend.services.categorizer import get_paths_for_category

router = APIRouter()


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


@router.get("/grid")
async def get_grid(
    n: int = 25,
    models: str = Query(default="dynamic_gan"),  # comma-separated
    seed: int = None,
    category: str = Query(default=None),
):
    if seed is None:
        seed = int(time.time() * 1000) % (2**32)

    model_list = [m.strip() for m in models.split(",")]

    # Get paths — filtered by category or random
    if category:
        from backend.services.categorizer import get_paths_for_category
        all_paths = get_paths_for_category(category)
        if not all_paths:
            return JSONResponse({"results": [], "models": model_list, "seed": seed})
        rng = np.random.default_rng(seed)
        n = min(n, len(all_paths))
        idxs = rng.choice(len(all_paths), n, replace=False)
        paths = [all_paths[i] for i in idxs]
    else:
        paths = get_random_val_images(n, seed=seed)

    results = []
    for i, path in enumerate(paths):
        pil_img = Image.open(path).convert("RGB")
        grayscale = get_L_pil(pil_img)
        ground_truth = pil_to_ground_truth(pil_img, original_size=pil_img.size)

        colorized_outputs = {}
        for model in model_list:
            colorized_outputs[model] = pil_to_base64(colorize(pil_img, model_name=model))

        results.append({
            "id": i,
            "grayscale": pil_to_base64(grayscale),
            "colorized": colorized_outputs,
            "ground_truth": pil_to_base64(ground_truth),
        })

    return JSONResponse({"results": results, "models": model_list, "seed": seed})