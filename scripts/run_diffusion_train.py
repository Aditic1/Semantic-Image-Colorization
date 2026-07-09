"""
Train lightweight diffusion model for multi-colorization.
Usage: python3 scripts/run_diffusion_train.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import glob
import numpy as np
from fastai.data.external import untar_data, URLs

from models.diffusion import LightDiffusionUNet
from data.dataset import make_dataloaders
from training.train_diffusion import train_diffusion
from config import RANDOM_SEED, DATASET_SIZE, TRAIN_SPLIT, CHECKPOINT_DIR, device
import os

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Data
coco_path = str(untar_data(URLs.COCO_SAMPLE)) + "/train_sample"
paths = glob.glob(coco_path + "/*.jpg")

np.random.seed(RANDOM_SEED)
paths_subset = np.random.choice(paths, DATASET_SIZE, replace=False)

rand_idxs = np.random.permutation(DATASET_SIZE)
train_paths = paths_subset[rand_idxs[:TRAIN_SPLIT]]
val_paths = paths_subset[rand_idxs[TRAIN_SPLIT:]]

train_dl = make_dataloaders(train_paths, 'train')

print(f"Train: {len(train_paths)}")

# Model
diffusion_model = LightDiffusionUNet(in_c=3, out_c=2).to(device)

# Train
train_diffusion(diffusion_model, train_dl, epochs=30)