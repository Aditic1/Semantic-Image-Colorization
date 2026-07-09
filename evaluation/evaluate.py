import torch
import numpy as np

from evaluation.metrics import lab_to_rgb, compute_metrics


def evaluate(net_G, val_dl, device, label="MODEL"):
    net_G.eval()
    l1_loss = torch.nn.L1Loss()

    total_l1 = 0
    total_samples = 0
    all_fake = []
    all_real = []

    with torch.no_grad():
        for data in val_dl:
            L = data['L'].to(device)
            ab = data['ab'].to(device)

            fake_ab = net_G(L)

            loss = l1_loss(fake_ab, ab)
            total_l1 += loss.item() * L.size(0)
            total_samples += L.size(0)

            all_fake.append(lab_to_rgb(L.cpu(), fake_ab.cpu()))
            all_real.append(lab_to_rgb(L.cpu(), ab.cpu()))

    avg_l1 = total_l1 / total_samples
    all_fake = np.concatenate(all_fake)
    all_real = np.concatenate(all_real)

    psnr, ssim = compute_metrics(all_fake, all_real)

    print(f"\n===== {label} EVALUATION =====")
    print(f"L1   : {avg_l1:.5f}")
    print(f"PSNR : {psnr:.3f}")
    print(f"SSIM : {ssim:.4f}")

    return avg_l1, psnr, ssim
