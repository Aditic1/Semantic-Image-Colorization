import torch

SIZE = 256
BATCH_SIZE = 16
NUM_WORKERS = 4

PRETRAIN_EPOCHS = 20
PRETRAIN_LR = 1e-4

GAN_EPOCHS = 5
LR_G = 2e-4
LR_D = 2e-4
BETA1 = 0.5
BETA2 = 0.999
LAMBDA_L1 = 100.0

RANDOM_SEED = 123
DATASET_SIZE = 10000
TRAIN_SPLIT = 8000

CHECKPOINT_DIR = "checkpoints"

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")