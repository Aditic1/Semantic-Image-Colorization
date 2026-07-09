import torch
import torch.nn as nn
import clip
from collections import OrderedDict

class CLIPUNet(nn.Module):
    def __init__(self, out_c=2, base_dim=64, clip_dim=512, device='cuda'):
        super().__init__()

        self.clip_model, _ = clip.load("ViT-B/32", device=device)
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.clip_proj = nn.Linear(clip_dim, base_dim * 16)

        # Encoder
        self.enc1 = self._conv_block(1, base_dim)
        self.enc2 = self._conv_block(base_dim, base_dim * 2)
        self.enc3 = self._conv_block(base_dim * 2, base_dim * 4)
        self.enc4 = self._conv_block(base_dim * 4, base_dim * 8)

        # Bottleneck
        self.bottleneck = self._conv_block(base_dim * 8, base_dim * 16)

        # Decoder
        self.up4 = nn.ConvTranspose2d(base_dim * 16, base_dim * 8, 2, stride=2)
        self.dec4 = self._conv_block(base_dim * 16, base_dim * 8)

        self.up3 = nn.ConvTranspose2d(base_dim * 8, base_dim * 4, 2, stride=2)
        self.dec3 = self._conv_block(base_dim * 8, base_dim * 4)

        self.up2 = nn.ConvTranspose2d(base_dim * 4, base_dim * 2, 2, stride=2)
        self.dec2 = self._conv_block(base_dim * 4, base_dim * 2)

        self.up1 = nn.ConvTranspose2d(base_dim * 2, base_dim, 2, stride=2)
        self.dec1 = self._conv_block(base_dim * 2, base_dim)

        self.out_conv = nn.Conv2d(base_dim, out_c, 1)
        self.pool = nn.MaxPool2d(2)

    def _conv_block(self, in_c, out_c):
        return nn.Sequential(OrderedDict([
            ('block', nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            ))
        ]))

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
        clip_cond = self.clip_proj(clip_emb).unsqueeze(-1).unsqueeze(-1)

        e1 = self.enc1(L)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))
        b = b + clip_cond

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)