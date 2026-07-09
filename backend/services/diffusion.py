import torch
import numpy as np
from PIL import Image
from typing import List

from models.diffusion import LightDiffusionUNet
from backend.utils.image import pil_to_L_tensor, lab_tensors_to_pil
from config import device, CHECKPOINT_DIR

T = 300
BETA_START = 1e-4
BETA_END = 0.02

betas = torch.linspace(BETA_START, BETA_END, T).to(device)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), alphas_cumprod[:-1]])


# Load once at import time
_diffusion_model = None


def get_diffusion_model():
    global _diffusion_model
    if _diffusion_model is None:
        path = f"{CHECKPOINT_DIR}/diffusion_final.pth"
        model = LightDiffusionUNet(in_c=3, out_c=2).to(device)
        state = torch.load(path, map_location=device)
        model.load_state_dict(state)
        model.eval()
        _diffusion_model = model
        print("Loaded diffusion model.")
    return _diffusion_model


@torch.no_grad()
def p_sample(model, x, L, t_idx):
    """Single reverse diffusion step."""
    t = torch.tensor([t_idx], device=device)

    x_input = torch.cat([x, L], dim=1)
    pred_noise = model(x_input, t)

    beta_t = betas[t_idx]
    alpha_t = alphas[t_idx]
    alpha_cumprod_t = alphas_cumprod[t_idx]

    # Reverse step
    coef = beta_t / (1. - alpha_cumprod_t) ** 0.5
    mean = (1. / alpha_t ** 0.5) * (x - coef * pred_noise)

    if t_idx == 0:
        return mean
    else:
        noise = torch.randn_like(x)
        return mean + beta_t ** 0.5 * noise


INFERENCE_STEPS = 300

@torch.no_grad()
def sample_colorizations(pil_img: Image.Image, n_samples: int = 2) -> List[Image.Image]:
    model = get_diffusion_model()
    L, original_size = pil_to_L_tensor(pil_img)
    L = L.to(device)

    results = []
    for _ in range(n_samples):
        ab = torch.randn(1, 2, L.shape[2], L.shape[3]).to(device)

        for t_idx in reversed(range(INFERENCE_STEPS)):
            ab = p_sample(model, ab, L, t_idx)

        colorized = lab_tensors_to_pil(L.cpu(), ab.cpu(), original_size)
        results.append(colorized)

    return results