import torch
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from PIL import Image

from models.generator import build_res_unet
from models.clip_unet import CLIPUNet
from models.clip_resnet_unet import CLIPResNetUNet
from models.clip_dynamic_unet import CLIPDynamicUNet
from backend.utils.image import pil_to_L_tensor, lab_tensors_to_pil
from config import device, CHECKPOINT_DIR


MODEL_CONFIGS = {
    "dynamic_gan": {
        "checkpoint": f"{CHECKPOINT_DIR}/generator_gan_final.pth",
        "builder": lambda: build_res_unet(),
    },
    "dynamic_l1": {
        "checkpoint": f"{CHECKPOINT_DIR}/res18_unet_pretrained_final.pth",
        "builder": lambda: build_res_unet(),
    },
    "clip_dynamic_gan": {
        "checkpoint": f"{CHECKPOINT_DIR}/clip_dynamic_gan_final.pth",
        "builder": lambda: CLIPDynamicUNet(out_c=2, device=device),
    },
    "clip_dynamic_l1": {
        "checkpoint": f"{CHECKPOINT_DIR}/clip_dynamic_final.pth",
        "builder": lambda: CLIPDynamicUNet(out_c=2, device=device),
    },
    "clip_custom_gan": {
        "checkpoint": f"{CHECKPOINT_DIR}/clip_gan_final.pth",
        "builder": lambda: CLIPUNet(out_c=2, base_dim=64, device=device),
    },
    "clip_custom_l1": {
        "checkpoint": f"{CHECKPOINT_DIR}/clip_unet_final.pth",
        "builder": lambda: CLIPUNet(out_c=2, base_dim=64, device=device),
    },
    "clip_resnet_gan": {
        "checkpoint": f"{CHECKPOINT_DIR}/clip_resnet_gan_final.pth",
        "builder": lambda: CLIPResNetUNet(out_c=2, base_dim=64, device=device),
    },
    "clip_resnet_l1": {
        "checkpoint": f"{CHECKPOINT_DIR}/clip_resnet_final.pth",
        "builder": lambda: CLIPResNetUNet(out_c=2, base_dim=64, device=device),
    },
}


class ModelRegistry:
    def __init__(self):
        self.models = {}

    def load(self, name: str):
        config = MODEL_CONFIGS[name]
        net_G = config["builder"]()
        state = torch.load(config["checkpoint"], map_location=device)
        if isinstance(state, dict) and "net_G" in state:
            net_G.load_state_dict(state["net_G"])
        else:
            net_G.load_state_dict(state)
        net_G = net_G.to(device)
        net_G.eval()
        self.models[name] = net_G
        print(f"Loaded model: {name}")

    def get(self, name: str):
        if name not in self.models:
            raise ValueError(f"Model '{name}' not loaded.")
        return self.models[name]

    def available(self):
        return list(self.models.keys())


registry = ModelRegistry()


def colorize(pil_img: Image.Image, model_name: str = "dynamic_gan") -> Image.Image:
    net_G = registry.get(model_name)
    L, original_size = pil_to_L_tensor(pil_img)
    L = L.to(device)
    with torch.no_grad():
        ab = net_G(L)
    return lab_tensors_to_pil(L.cpu(), ab.cpu(), original_size)


def get_L_pil(pil_img: Image.Image) -> Image.Image:
    L, original_size = pil_to_L_tensor(pil_img)
    L_display = ((L + 1.) * 127.5).squeeze().numpy().astype("uint8")
    img = Image.fromarray(L_display, mode='L')
    return img.resize(original_size, Image.BICUBIC)