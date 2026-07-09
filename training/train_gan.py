import os
import torch
from tqdm import tqdm

from config import GAN_EPOCHS, CHECKPOINT_DIR
from evaluation.visualize import visualize_pretrained


def train_gan(model, train_dl, val_dl, epochs=GAN_EPOCHS):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    for epoch in range(epochs):
        model.net_G.train()
        model.net_D.train()

        total_G = 0
        total_D = 0

        for data in tqdm(train_dl, desc=f"GAN Epoch {epoch+1}/{epochs}"):
            model.setup_input(data)
            model.optimize()

            total_G += model.loss_G.item()
            total_D += model.loss_D.item()

        avg_G = total_G / len(train_dl)
        avg_D = total_D / len(train_dl)

        print(f"\n===== GAN Epoch {epoch+1}/{epochs} =====")
        print(f"Avg G Loss: {avg_G:.4f}")
        print(f"Avg D Loss: {avg_D:.4f}")

        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"gan_epoch_{epoch+1}.pth")
        torch.save({
            "epoch": epoch + 1,
            "net_G": model.net_G.state_dict(),
            "net_D": model.net_D.state_dict(),
            "opt_G": model.opt_G.state_dict(),
            "opt_D": model.opt_D.state_dict()
        }, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

        visualize_pretrained(model.net_G, val_dl, model.device)

    torch.save(model.net_G.state_dict(), f"{CHECKPOINT_DIR}/generator_gan_final.pth")
    print("GAN training complete. Final generator saved.")
