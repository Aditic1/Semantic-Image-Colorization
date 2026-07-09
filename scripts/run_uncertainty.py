"""
Uncertainty estimation via MC Dropout.
Usage: python3 scripts/run_uncertainty.py --weights checkpoints/generator_gan_final.pth --n_samples 10
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch import nn

from models.generator import build_res_unet
from data.dataset import make_dataloaders
from evaluation.metrics import lab_to_rgb
from config import device, RANDOM_SEED, DATASET_SIZE, TRAIN_SPLIT

import glob
import argparse
import numpy as np
from fastai.data.external import untar_data, URLs


def inject_dropout(model, p=0.1):
    for name, module in model.named_children():
        if isinstance(module, nn.Sequential) or hasattr(module, 'named_children'):
            inject_dropout(module, p)
        if isinstance(module, (nn.ReLU, nn.LeakyReLU)):
            setattr(model, name, nn.Sequential(module, nn.Dropout2d(p=p)))


def enable_dropout(model):
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()


def run_mc_dropout(net_G, L, n_samples=10):
    samples = []
    with torch.no_grad():
        for _ in range(n_samples):
            out = net_G(L)
            samples.append(out.cpu())
    samples = torch.stack(samples)          # (N, B, 2, H, W)
    mean_ab = samples.mean(dim=0)           # (B, 2, H, W)
    variance = samples.var(dim=0).mean(dim=1, keepdim=True)  # (B, 1, H, W)
    return mean_ab, variance


def visualize_uncertainty(L, mean_ab, variance, real_ab, num_images=5):
    fake_rgb = lab_to_rgb(L, mean_ab)
    real_rgb = lab_to_rgb(L, real_ab)
    var_np = variance.squeeze(1).numpy()  # (B, H, W)

    fig, axes = plt.subplots(4, num_images, figsize=(15, 10))

    titles = ['Grayscale Input', 'Colorized (mean)', 'Ground Truth', 'Uncertainty']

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

    for ax, title in zip(axes[:, 0], titles):
        ax.set_ylabel(title, fontsize=10)

    plt.tight_layout()
    plt.savefig('uncertainty.png', dpi=100)
    plt.show()
    print("Saved: uncertainty.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--n_samples', type=int, default=10)
    parser.add_argument('--dropout_p', type=float, default=0.1)
    args = parser.parse_args()

    # Data
    coco_path = str(untar_data(URLs.COCO_SAMPLE)) + "/train_sample"
    paths = glob.glob(coco_path + "/*.jpg")

    np.random.seed(RANDOM_SEED)
    paths_subset = np.random.choice(paths, DATASET_SIZE, replace=False)
    rand_idxs = np.random.permutation(DATASET_SIZE)
    val_paths = paths_subset[rand_idxs[TRAIN_SPLIT:]]
    val_dl = make_dataloaders(val_paths, 'val')

    # Load model
    net_G = build_res_unet()
    state = torch.load(args.weights, map_location=device)
    if isinstance(state, dict) and "net_G" in state:
        net_G.load_state_dict(state["net_G"])
    else:
        net_G.load_state_dict(state)

    net_G = net_G.to(device)

    # Inject and enable dropout
    inject_dropout(net_G, p=args.dropout_p)
    enable_dropout(net_G)

    # Run on one batch
    data = next(iter(val_dl))
    L = data['L'].to(device)
    real_ab = data['ab']

    mean_ab, variance = run_mc_dropout(net_G, L, n_samples=args.n_samples)

    visualize_uncertainty(L.cpu(), mean_ab, variance, real_ab, num_images=5)