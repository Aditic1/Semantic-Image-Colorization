import glob
import numpy as np
from pathlib import Path
from fastai.data.external import untar_data, URLs

from config import RANDOM_SEED, DATASET_SIZE, TRAIN_SPLIT


def get_val_paths():
    """Return the same val split used during training."""
    coco_path = str(untar_data(URLs.COCO_SAMPLE)) + "/train_sample"
    paths = glob.glob(coco_path + "/*.jpg")

    np.random.seed(RANDOM_SEED)
    paths_subset = np.random.choice(paths, DATASET_SIZE, replace=False)

    rand_idxs = np.random.permutation(DATASET_SIZE)
    val_paths = paths_subset[rand_idxs[TRAIN_SPLIT:]]

    return val_paths


def get_random_val_images(n=5, seed=None):
    """Return n random image paths from the val set."""
    val_paths = get_val_paths()
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(val_paths), n, replace=False)
    return [val_paths[i] for i in idxs]