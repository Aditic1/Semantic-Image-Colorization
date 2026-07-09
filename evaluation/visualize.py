import torch
import matplotlib.pyplot as plt

from evaluation.metrics import lab_to_rgb


def visualize_pretrained(net_G, val_dl, device, num_images=5):
    net_G.eval()
    data = next(iter(val_dl))

    L = data['L'].to(device)
    ab = data['ab'].to(device)

    with torch.no_grad():
        fake_ab = net_G(L)

    fake_rgb = lab_to_rgb(L.cpu(), fake_ab.cpu())
    real_rgb = lab_to_rgb(L.cpu(), ab.cpu())

    plt.figure(figsize=(15, 8))
    for i in range(num_images):
        plt.subplot(3, num_images, i + 1)
        plt.imshow(L[i][0].cpu(), cmap='gray')
        plt.axis("off")

        plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow(fake_rgb[i])
        plt.axis("off")

        plt.subplot(3, num_images, i + 1 + 2 * num_images)
        plt.imshow(real_rgb[i])
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("visualization.png", dpi=100)
    plt.show()
