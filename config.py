from typing import NamedTuple
import numpy as np

DATA_GLOB = "./data/EV__*.parquet"
CACHE_DIR = "cache"
EIN = "[72_1]S7-Schweißmaschine - Schweißen EIN (M215_0)"

N_SAMPLES = 300
RANDOM_STATE = 0

LATENT = 8
HIDDEN_CHANNELS = 32
KERNEL_SIZE = 5
PADDING = KERNEL_SIZE // 2
EPOCHS = 100
LR = 1e-3
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-3
VALIDATION_FRAC = 0.2

assert N_SAMPLES % 4 == 0

