import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import colorize, demo, uncertainty, diffusion, grid
from backend.services.inference import registry
from backend.services.categorizer import build_category_index

app = FastAPI(title="Semantic Image Colorizer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def load_models():
    registry.load("dynamic_gan")
    registry.load("dynamic_l1")
    registry.load("clip_dynamic_gan")
    registry.load("clip_dynamic_l1")
    registry.load("clip_custom_gan")
    registry.load("clip_custom_l1")
    registry.load("clip_resnet_gan")
    registry.load("clip_resnet_l1")
    build_category_index()

@app.get("/health")
async def health():
    return {"status": "ok", "models": registry.available()}

@app.get("/categories")
async def categories():
    from backend.services.categorizer import get_all_categories, CATEGORY_LABELS
    return {"categories": [{"value": c, "label": CATEGORY_LABELS[c]} for c in get_all_categories()]}

app.include_router(colorize.router)
app.include_router(demo.router)
app.include_router(uncertainty.router)
app.include_router(diffusion.router)
app.include_router(grid.router)