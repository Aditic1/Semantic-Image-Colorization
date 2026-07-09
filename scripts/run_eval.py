"""
Evaluate and visualize a saved generator checkpoint.
Usage:
    python scripts/run_eval.py --weights checkpoints/generator_gan_final.pth
    python scripts/run_eval.py --weights checkpoints/res18_unet_pretrained_final.pth --label PRETRAINED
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
from evaluation.evaluate import evaluate
from evaluation.visualize import visualize_pretrained
from config import RANDOM_SEED, DATASET_SIZE, TRAIN_SPLIT, device

parser = argparse.ArgumentParser()
parser.add_argument('--weights', type=str, required=True, help='Path to generator .pth')
parser.add_argument('--label', type=str, default='MODEL', help='Label for eval output')
args = parser.parse_args()

# Data
coco_path = str(untar_data(URLs.COCO_SAMPLE)) + "/train_sample"
paths = glob.glob(coco_path + "/*.jpg")

np.random.seed(RANDOM_SEED)
paths_subset = np.random.choice(paths, DATASET_SIZE, replace=False)

rand_idxs = np.random.permutation(DATASET_SIZE)
val_paths = paths_subset[rand_idxs[TRAIN_SPLIT:]]
val_dl = make_dataloaders(val_paths, 'val')

# Load model — handles both raw state_dict and GAN checkpoint format
net_G = build_res_unet()
state = torch.load(args.weights, map_location=device)

if isinstance(state, dict) and "net_G" in state:
    net_G.load_state_dict(state["net_G"])
else:
    net_G.load_state_dict(state)

net_G = net_G.to(device)
print(f"Loaded: {args.weights}")

# Eval + visualize
evaluate(net_G, val_dl, device, label=args.label)
visualize_pretrained(net_G, val_dl, device)
