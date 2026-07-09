import torch
from torch import nn, optim
from tqdm import tqdm

from config import PRETRAIN_EPOCHS, PRETRAIN_LR, CHECKPOINT_DIR, device


def pretrain_generator(net_G, train_dl, epochs=PRETRAIN_EPOCHS):
    opt = optim.Adam(net_G.parameters(), lr=PRETRAIN_LR)
    criterion = nn.L1Loss()

    for e in range(epochs):
        net_G.train()
        total_loss = 0

        for data in tqdm(train_dl, desc=f"Pretrain Epoch {e+1}/{epochs}"):
            L = data['L'].to(device)
            ab = data['ab'].to(device)

            preds = net_G(L)
            loss = criterion(preds, ab)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_dl)
        print(f"Pretrain Epoch {e+1}/{epochs} | L1: {avg_loss:.4f}")

        torch.save(
            net_G.state_dict(),
            f"{CHECKPOINT_DIR}/res18_unet_pretrain_epoch_{e+1}.pth"
        )

    torch.save(net_G.state_dict(), f"{CHECKPOINT_DIR}/res18_unet_pretrained_final.pth")
    print("Pretrain complete. Final weights saved.")
