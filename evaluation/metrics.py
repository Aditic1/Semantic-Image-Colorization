import torch
import numpy as np
from skimage.color import lab2rgb
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim


def lab_to_rgb(L, ab):
    L = (L + 1.) * 50.
    ab = ab * 110.
    Lab = torch.cat([L, ab], dim=1).permute(0, 2, 3, 1).cpu().numpy()
    return np.stack([lab2rgb(img) for img in Lab])


def compute_metrics(fake_rgb, real_rgb):
    psnr_total = 0
    ssim_total = 0
    for f, r in zip(fake_rgb, real_rgb):
        psnr_total += compare_psnr(r, f, data_range=1.0)
        ssim_total += compare_ssim(r, f, channel_axis=-1, data_range=1.0)
    return psnr_total / len(fake_rgb), ssim_total / len(fake_rgb)
