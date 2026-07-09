import torch
import numpy as np
from PIL import Image

from models.generator import build_res_unet
from backend.utils.image import pil_to_L_tensor, lab_tensors_to_pil, tensor_to_heatmap_pil
from config import device, CHECKPOINT_DIR

ENSEMBLE_CHECKPOINTS = [
    f"{CHECKPOINT_DIR}/gan_epoch_1.pth",
    f"{CHECKPOINT_DIR}/gan_epoch_4.pth",
    f"{CHECKPOINT_DIR}/gan_epoch_5.pth",
]

_ensemble_models = None


def load_ensemble():
    models = []
    for path in ENSEMBLE_CHECKPOINTS:
        net_G = build_res_unet()
        state = torch.load(path, map_location=device)
        if isinstance(state, dict) and "net_G" in state:
            net_G.load_state_dict(state["net_G"])
        else:
            net_G.load_state_dict(state)
        net_G = net_G.to(device)
        net_G.eval()
        models.append(net_G)
    return models


def get_ensemble():
    global _ensemble_models
    if _ensemble_models is None:
        _ensemble_models = load_ensemble()
    return _ensemble_models


def get_uncertainty(pil_img: Image.Image):
    models = get_ensemble()
    L, original_size = pil_to_L_tensor(pil_img)
    L = L.to(device)

    samples = []
    with torch.no_grad():
        for net_G in models:
            ab = net_G(L)
            samples.append(ab.cpu())

    samples = torch.stack(samples)
    variance = samples.var(dim=0).mean(dim=1, keepdim=True)

    best_ab = samples[-1]
    colorized = lab_tensors_to_pil(L.cpu(), best_ab, original_size)
    heatmap = tensor_to_heatmap_pil(variance, original_size)

    return colorized, heatmap