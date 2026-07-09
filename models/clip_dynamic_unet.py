import torch
import torch.nn as nn
import clip
from fastai.vision.learner import create_body
from fastai.vision.models.unet import DynamicUnet
from torchvision.models import resnet18


class CLIPDynamicUNet(nn.Module):
    def __init__(self, out_c=2, size=256, clip_dim=512, device='cuda'):
        super().__init__()

        self.clip_model, _ = clip.load("ViT-B/32", device=device)
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.clip_proj = nn.Sequential(
            nn.Linear(clip_dim, 256 * 256),
        )

        resnet = resnet18(weights="IMAGENET1K_V1")
        body = create_body(resnet, n_in=2, cut=-2)
        self.unet = DynamicUnet(body, out_c, (size, size))

    def get_clip_embedding(self, L):
        rgb = L.repeat(1, 3, 1, 1)
        rgb = nn.functional.interpolate(rgb, size=(224, 224), mode='bilinear', align_corners=False)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).to(L.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).to(L.device).view(1, 3, 1, 1)
        rgb = (rgb + 1.) / 2.
        rgb = (rgb - mean) / std
        with torch.no_grad():
            embedding = self.clip_model.encode_image(rgb).float()
        return embedding

    def forward(self, L):
        clip_emb = self.get_clip_embedding(L)
        clip_map = self.clip_proj(clip_emb)
        clip_map = clip_map.view(-1, 1, 256, 256)
        x = torch.cat([L, clip_map], dim=1)
        return self.unet(x)