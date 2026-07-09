"""
Run GAN training starting from pretrained generator weights.
Usage: python scripts/run_gan.py --weights checkpoints/res18_unet_pretrained_final.pth
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import glob
import argparse
import numpy as np
import torch
from fastai.data.external import untar_data, URLs

from data.dataset import make_dataloaders
from models.generator import build_res_unet
from models.gan import MainModel
from training.train_gan import train_gan
from config import RANDOM_SEED, DATASET_SIZE, TRAIN_SPLIT, CHECKPOINT_DIR, device

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument('--weights', type=str, required=True, help='Path to pretrained generator .pth')
args = parser.parse_args()

# Data
coco_path = str(untar_data(URLs.COCO_SAMPLE)) + "/train_sample"
paths = glob.glob(coco_path + "/*.jpg")

np.random.seed(RANDOM_SEED)
paths_subset = np.random.choice(paths, DATASET_SIZE, replace=False)

rand_idxs = np.random.permutation(DATASET_SIZE)
train_paths = paths_subset[rand_idxs[:TRAIN_SPLIT]]
val_paths = paths_subset[rand_idxs[TRAIN_SPLIT:]]

train_dl = make_dataloaders(train_paths, 'train')
val_dl = make_dataloaders(val_paths, 'val')

print(f"Train: {len(train_paths)} | Val: {len(val_paths)}")

# Load pretrained generator
net_G = build_res_unet()
net_G.load_state_dict(torch.load(args.weights, map_location=device))
print(f"Loaded pretrained weights from: {args.weights}")

# GAN
model = MainModel(net_G)
train_gan(model, train_dl, val_dl)
