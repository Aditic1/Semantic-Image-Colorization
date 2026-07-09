import io
import base64
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

from backend.services.diffusion import sample_colorizations

router = APIRouter()


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


@router.post("/diffusion")
async def diffusion_samples(
    file: UploadFile = File(...),
    n_samples: int = 4
):
    if n_samples < 1 or n_samples > 8:
        raise HTTPException(status_code=400, detail="n_samples must be between 1 and 8.")

    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    colorizations = sample_colorizations(pil_img, n_samples=n_samples)

    return JSONResponse({
        "samples": [pil_to_base64(img) for img in colorizations]
    })