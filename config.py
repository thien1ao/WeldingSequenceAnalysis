from typing import NamedTuple
import numpy as np

DATA_GLOB = "./data/EV__*.parquet"
CACHE_DIR = "cache"
EIN = "[72_1]S7-Schweißmaschine - Schweißen EIN (M215_0)"

N_SAMPLES = 300
PCA_VARIANCE = 0.95

K_MAX = 10
KMEANS_N_INIT = 50
N_CLUSTERS = 3
RANDOM_STATE = 0

EPS_LIST = [80, 90, 97]
MIN_SAMPLES = [5, 10, 15, 20]
MAX_NOISE = 0.2
N_BEST = 5

N_SEQ = 2
CHOSEN_CLUSTER = 0
ENVELOPE_SIZE = 100

class Styles(NamedTuple):
    cluster_colors: list
    chosen_color: str
    outlier_styles: list

PALETTE = ["#264653", "#E76F51", "#2A9D8F", "#E9C46A", "#6D597A", "#355070", "#B56576", "#EAAC8B"]

STYLES = Styles(
    cluster_colors=PALETTE[:4],
    chosen_color="#000000",
    outlier_styles=[("#B56576", "--"), ("#6D597A", "-.")]
)
