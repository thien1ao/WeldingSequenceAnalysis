from typing import NamedTuple
import matplotlib.pyplot as plt

DATA_GLOB = "./data/Daten/EV__*.parquet"
CACHE_DIR = "cache"
EIN = "[72_1]S7-Schweißmaschine - Schweißen EIN (M215_0)"

N_SAMPLES = 300
PCA_VARIANCE = 0.95

# KMeans
K_MAX = 10
KMEANS_N_INIT = 50
N_CLUSTERS = 3
RANDOM_STATE = 0

# DBSCAN
EPS_LIST = [64, 70, 77, 84, 90, 97, 103, 110]
MIN_SAMPLES = [3, 5, 8, 15, 30, 45, 60, 80, 100]
MAX_NOISE = 0.2
N_BEST = 5

N_SEQ = 2
CHOSEN_CLUSTER = 0

N_TEST = 300
TOP_N = 20
K_LIST = [5, 10, 20, 40]
NN_LIST = [5, 10, 20, 35, 50]
K_PLOT, NN_PLOT = 10, 20
IFOREST_TREES = 300

PALETTE = plt.get_cmap("tab10").colors
ENVELOPE_SIZE = 100


class Styles(NamedTuple):
    cluster_colors: list
    chosen_color: str
    outlier_styles: list


STYLES = Styles(
    cluster_colors=["blue", "orange", "green"],
    chosen_color="black",
    outlier_styles=[("red", "--"), ("purple", "-.")],
)
