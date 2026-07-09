# Image Colorizer

DynamicUNet + GAN pipeline for automatic image colorization using LAB color space.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Pretrain generator (L1 only)
```bash
python scripts/run_pretrain.py
```

### 2. GAN training (from pretrained weights)
```bash
python scripts/run_gan.py --weights checkpoints/res18_unet_pretrained_final.pth
```

### 3. Evaluate a checkpoint
```bash
# Pretrained generator
python scripts/run_eval.py --weights checkpoints/res18_unet_pretrained_final.pth --label PRETRAINED

# GAN generator
python scripts/run_eval.py --weights checkpoints/generator_gan_final.pth --label GAN

# GAN epoch checkpoint
python scripts/run_eval.py --weights checkpoints/gan_epoch_3.pth --label GAN_EP3
```

## Structure

```
colorizer/
├── data/dataset.py          # Dataset + dataloaders
├── models/
│   ├── generator.py         # ResNet18 DynamicUNet
│   ├── discriminator.py     # PatchDiscriminator
│   └── gan.py               # MainModel, GANLoss, weight init
├── training/
│   ├── pretrain.py          # L1 pretraining loop
│   └── train_gan.py         # GAN training loop
├── evaluation/
│   ├── metrics.py           # lab_to_rgb, PSNR, SSIM
│   ├── evaluate.py          # Full val set evaluation
│   └── visualize.py         # Side-by-side visualization
├── scripts/                 # Entry points
├── config.py                # All hyperparameters
└── requirements.txt
```

## Notes
- Drop your `.pth` files into `checkpoints/` before running eval
- `run_eval.py` handles both raw state_dict and GAN checkpoint formats automatically
