import io
import base64
import time
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

from backend.services.inference import colorize, get_L_pil
from backend.services.ensemble import get_uncertainty
from backend.utils.dataset import get_random_val_images

router = APIRouter()


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


@router.get("/demo")
async def get_demo(n: int = 5, model: str = "dynamic_gan", seed: int = None):
    if seed is None:
        seed = int(time.time() * 1000) % (2**32)

    paths = get_random_val_images(n, seed=seed)
    results = []

    for i, path in enumerate(paths):
        pil_img = Image.open(path).convert("RGB")
        grayscale = get_L_pil(pil_img)
        colorized = colorize(pil_img, model_name=model)

        results.append({
            "id": i,
            "path": path,
            "grayscale": pil_to_base64(grayscale),
            "colorized": pil_to_base64(colorized),
        })

    return JSONResponse({"results": results, "model": model, "seed": seed})


@router.get("/demo/uncertainty")
async def get_demo_uncertainty(path: str):
    try:
        pil_img = Image.open(path).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not open image.")

    colorized, heatmap = get_uncertainty(pil_img)

    return JSONResponse({
        "colorized": pil_to_base64(colorized),
        "heatmap": pil_to_base64(heatmap)
    })