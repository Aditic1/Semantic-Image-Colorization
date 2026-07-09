import torch
import numpy as np
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from torchvision import transforms

from config import SIZE


def pil_to_L_tensor(img: Image.Image):
    """Convert a PIL image to normalized L channel tensor. Returns (tensor, original_size)."""
    img = img.convert("RGB")
    original_size = img.size  # (W, H)
    img = img.resize((SIZE, SIZE), Image.BICUBIC)
    img_np = np.array(img)
    img_lab = rgb2lab(img_np).astype("float32")
    img_lab = transforms.ToTensor()(img_lab)
    L = img_lab[[0], ...] / 50. - 1.
    return L.unsqueeze(0), original_size


def lab_tensors_to_pil(L: torch.Tensor, ab: torch.Tensor, original_size=None) -> Image.Image:
    """Convert L and ab tensors back to a PIL RGB image."""
    L = (L + 1.) * 50.
    ab = ab * 110.
    Lab = torch.cat([L, ab], dim=1).squeeze(0).permute(1, 2, 0).numpy()
    rgb = lab2rgb(Lab)
    rgb = (rgb * 255).astype(np.uint8)
    img = Image.fromarray(rgb)
    if original_size:
        img = img.resize(original_size, Image.BICUBIC)
    return img


def tensor_to_heatmap_pil(variance: torch.Tensor, original_size=None) -> Image.Image:
    import matplotlib.pyplot as plt
    import io

    var_np = variance.squeeze().numpy()
    var_np = (var_np - var_np.min()) / (var_np.max() - var_np.min() + 1e-8)

    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(var_np, cmap='hot')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlabel("Width (pixels)")
    ax.set_ylabel("Height (pixels)")
    ax.set_title("Uncertainty Map")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    img = Image.open(buf).copy()
    if original_size:
        img = img.resize(original_size, Image.BICUBIC)
    return img

def pil_to_ground_truth(img: Image.Image, original_size=None) -> Image.Image:
    """Return original color image resized to match model output size."""
    img = img.convert("RGB")
    if original_size:
        return img.resize(original_size, Image.BICUBIC)
    return img.resize((SIZE, SIZE), Image.BICUBIC)