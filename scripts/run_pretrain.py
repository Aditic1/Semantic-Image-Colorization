"""
Run pretraining from scratch.
Usage: python scripts/run_pretrain.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import glob
import numpy as np
from fastai.data.external import untar_data, URLs

from data.dataset import make_dataloaders
from models.generator import build_res_unet
from training.pretrain import pretrain_generator
from config import RANDOM_SEED, DATASET_SIZE, TRAIN_SPLIT, CHECKPOINT_DIR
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
val_dl = make_dataloaders(val_paths, 'val')

print(f"Train: {len(train_paths)} | Val: {len(val_paths)}")

# Model
net_G = build_res_unet()

# Train
pretrain_generator(net_G, train_dl)
