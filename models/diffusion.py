import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, t):
        t = t.float().view(-1, 1)
        return self.fc(t)


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, time_dim):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.SiLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.SiLU()
        )
        self.time_fc = nn.Linear(time_dim, out_c)

    def forward(self, x, t_emb):
        x = self.conv1(x)
        t = self.time_fc(t_emb).unsqueeze(-1).unsqueeze(-1)
        x = x + t
        x = self.conv2(x)
        return x


class LightDiffusionUNet(nn.Module):
    def __init__(self, in_c=3, out_c=2, base_dim=64, time_dim=128):
        super().__init__()
        # in_c = 2 (noisy ab) + 1 (L conditioning) = 3
        self.time_emb = TimeEmbedding(time_dim)

        # Encoder
        self.enc1 = ConvBlock(in_c, base_dim, time_dim)
        self.enc2 = ConvBlock(base_dim, base_dim * 2, time_dim)
        self.enc3 = ConvBlock(base_dim * 2, base_dim * 4, time_dim)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(base_dim * 4, base_dim * 8, time_dim)

        # Decoder
        self.up3 = nn.ConvTranspose2d(base_dim * 8, base_dim * 4, 2, stride=2)
        self.dec3 = ConvBlock(base_dim * 8, base_dim * 4, time_dim)

        self.up2 = nn.ConvTranspose2d(base_dim * 4, base_dim * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_dim * 4, base_dim * 2, time_dim)

        self.up1 = nn.ConvTranspose2d(base_dim * 2, base_dim, 2, stride=2)
        self.dec1 = ConvBlock(base_dim * 2, base_dim, time_dim)

        self.out_conv = nn.Conv2d(base_dim, out_c, 1)

    def forward(self, x, t):
        # x: (B, 3, H, W) — noisy ab + L
        # t: (B,) — timestep
        t_emb = self.time_emb(t)

        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(self.pool(e1), t_emb)
        e3 = self.enc3(self.pool(e2), t_emb)

        b = self.bottleneck(self.pool(e3), t_emb)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1), t_emb)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), t_emb)

        return self.out_conv(d1)