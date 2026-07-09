import os
import torch
import torch.nn as nn
from tqdm import tqdm

from config import device, CHECKPOINT_DIR

T = 300
BETA_START = 1e-4
BETA_END = 0.02

betas = torch.linspace(BETA_START, BETA_END, T).to(device)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)


def q_sample(ab, t, noise=None):
    """Forward diffusion — add noise to ab channels at timestep t."""
    if noise is None:
        noise = torch.randn_like(ab)
    sqrt_alphas_cumprod = alphas_cumprod[t] ** 0.5
    sqrt_one_minus = (1. - alphas_cumprod[t]) ** 0.5
    sqrt_alphas_cumprod = sqrt_alphas_cumprod.view(-1, 1, 1, 1)
    sqrt_one_minus = sqrt_one_minus.view(-1, 1, 1, 1)
    return sqrt_alphas_cumprod * ab + sqrt_one_minus * noise, noise


def train_diffusion(diffusion_model, train_dl, epochs=30, lr=2e-4):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    optimizer = torch.optim.Adam(diffusion_model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    diffusion_model.train()

    for epoch in range(epochs):
        total_loss = 0

        for data in tqdm(train_dl, desc=f"Diffusion Epoch {epoch+1}/{epochs}"):
            L = data['L'].to(device)
            ab = data['ab'].to(device)

            t = torch.randint(0, T, (L.size(0),), device=device)
            noisy_ab, noise = q_sample(ab, t)

            # Concatenate L as conditioning
            x_input = torch.cat([noisy_ab, L], dim=1)  # (B, 3, H, W)

            pred_noise = diffusion_model(x_input, t)
            loss = criterion(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_dl)
        print(f"Diffusion Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

        if (epoch + 1) % 5 == 0:
            torch.save(
                diffusion_model.state_dict(),
                f"{CHECKPOINT_DIR}/diffusion_epoch_{epoch+1}.pth"
            )

    torch.save(diffusion_model.state_dict(), f"{CHECKPOINT_DIR}/diffusion_final.pth")
    print("Diffusion training complete.")