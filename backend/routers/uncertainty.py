import io
import base64
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

from backend.services.ensemble import get_uncertainty

router = APIRouter()


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


@router.post("/uncertainty")
async def uncertainty_map(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    colorized, heatmap = get_uncertainty(pil_img)

    return JSONResponse({
        "colorized": pil_to_base64(colorized),
        "heatmap": pil_to_base64(heatmap)
    })