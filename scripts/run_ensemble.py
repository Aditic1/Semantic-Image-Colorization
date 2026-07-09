"""
Uncertainty estimation via Deep Ensemble (multiple checkpoints).
Usage: python3 scripts/run_ensemble.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
from fastai.data.external import untar_data, URLs

from models.generator import build_res_unet
from data.dataset import make_dataloaders
from evaluation.metrics import lab_to_rgb
from config import device, RANDOM_SEED, DATASET_SIZE, TRAIN_SPLIT

ENSEMBLE_WEIGHTS = [
    "checkpoints/gan_epoch_1.pth",
    "checkpoints/gan_epoch_4.pth",
    "checkpoints/gan_epoch_5.pth",
]
BEST_WEIGHTS = "checkpoints/gan_epoch_5.pth"


def load_generator(path):
    net_G = build_res_unet()
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "net_G" in state:
        net_G.load_state_dict(state["net_G"])
    else:
        net_G.load_state_dict(state)
    net_G = net_G.to(device)
    net_G.eval()
    return net_G


def run_ensemble(models, best_model, L):
    # Uncertainty from variance across all ensemble members
    samples = []
    with torch.no_grad():
        for net_G in models:
            out = net_G(L)
            samples.append(out.cpu())
        # Best model output for display
        best_ab = best_model(L).cpu()

    samples = torch.stack(samples)                            # (N, B, 2, H, W)
    variance = samples.var(dim=0).mean(dim=1, keepdim=True)  # (B, 1, H, W)
    return best_ab, variance


def visualize_ensemble(L, best_ab, variance, real_ab, num_images=5):
    fake_rgb = lab_to_rgb(L, best_ab)
    real_rgb = lab_to_rgb(L, real_ab)
    var_np = variance.squeeze(1).numpy()

    fig, axes = plt.subplots(4, num_images, figsize=(15, 10))
    row_titles = ['Grayscale Input', 'Colorized (best model)', 'Ground Truth', 'Uncertainty']

    for i in range(num_images):
        axes[0, i].imshow(L[i][0], cmap='gray')
        axes[0, i].axis('off')

        axes[1, i].imshow(fake_rgb[i])
        axes[1, i].axis('off')

        axes[2, i].imshow(real_rgb[i])
        axes[2, i].axis('off')

        im = axes[3, i].imshow(var_np[i], cmap='hot')
        axes[3, i].axis('off')
        plt.colorbar(im, ax=axes[3, i], fraction=0.046, pad=0.04)

    for ax, title in zip(axes[:, 0], row_titles):
        ax.set_ylabel(title, fontsize=10)

    plt.tight_layout()
    plt.savefig('ensemble_uncertainty.png', dpi=100)
    plt.show()
    print("Saved: ensemble_uncertainty.png")


if __name__ == '__main__':
    # Data
    coco_path = str(untar_data(URLs.COCO_SAMPLE)) + "/train_sample"
    paths = glob.glob(coco_path + "/*.jpg")

    np.random.seed(RANDOM_SEED)
    paths_subset = np.random.choice(paths, DATASET_SIZE, replace=False)
    rand_idxs = np.random.permutation(DATASET_SIZE)
    val_paths = paths_subset[rand_idxs[TRAIN_SPLIT:]]
    val_dl = make_dataloaders(val_paths, 'val')

    # Load models
    models = [load_generator(p) for p in ENSEMBLE_WEIGHTS]
    best_model = load_generator(BEST_WEIGHTS)
    print(f"Loaded {len(models)} ensemble models + best model.")

    # Run on one batch
    data = next(iter(val_dl))
    L = data['L'].to(device)
    real_ab = data['ab']

    best_ab, variance = run_ensemble(models, best_model, L)
    visualize_ensemble(L.cpu(), best_ab, variance, real_ab, num_images=5)