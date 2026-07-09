import io
import base64
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from PIL import Image

from backend.services.inference import colorize, get_L_pil, registry

router = APIRouter()


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


@router.post("/colorize")
async def colorize_image(
    file: UploadFile = File(...),
    model: str = Query(default="dynamic_gan")
):
    print(f"[colorize] model={model}")

    if model not in registry.available():
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' not available. Choose from: {registry.available()}"
        )

    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    grayscale = get_L_pil(pil_img)
    colorized = colorize(pil_img, model_name=model)

    return JSONResponse({
        "grayscale": pil_to_base64(grayscale),
        "colorized": pil_to_base64(colorized),
        "model": model
    })