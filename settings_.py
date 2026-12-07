import matplotlib.pyplot as plt
from typing import NamedTuple

N_SAMPLES = 300
N_CLUSTERS = 3
MAX_NOISE = 0.2
N_BEST = 5
N_SEQ = 2
CHOSEN_CLUSTER = 0

palette = plt.get_cmap("tab10").colors
eps_list = [64, 70, 77, 84, 90, 97, 103, 110]
min_samples = [3, 5, 8, 15, 30, 45, 60, 80, 100]

class Styles(NamedTuple):
    cluster_colors: list
    chosen_color: str
    outlier_styles: list

STYLES = Styles(
    cluster_colors=["blue", "orange", "green"],
    chosen_color="black",
    outlier_styles=[("red", "--"), ("purple", "-.")],
)


TSNE_INIT_PERPLEXITY = 10
UMAP_INIT_MIN_N = 10
UMAP_INIT_MIN_DIST = 0.01

TSNE_PERPLEXITIES = [5, 15, 30, 50, 100]
UMAP_NEIGHBORS = [5, 15, 30, 50]
UMAP_MIN_DISTS = [0.1, 0.5, 1.0]
UMAP_N_COMPONENTS = [2, 3, 5, 10]

ENVELOPE_SIZE = 100
