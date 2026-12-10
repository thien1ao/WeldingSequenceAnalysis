from pathlib import Path
import matplotlib.pyplot as plt


def save(fig, path, show):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_curves(results, path=None, show=False):
    fig, ax = plt.subplots(figsize=(9, 5))

    for c, (seed, h) in enumerate(results.items()):
        x = range(1, len(h["train"]) + 1)
        ax.plot(x, h["train"], color=f"C{c}", label=f"train seed {seed}")
        ax.plot(x, h["val"], color=f"C{c}", linestyle="--", label=f"val mean, seed {seed}")
        ax.plot(x, h["val_median"], color=f"C{c}", linestyle=":", label=f"val median, seed {seed}") 

    ax.set(xlabel="epochs", ylabel="MSE", yscale="log")
    ax.grid(alpha=0.4)
    ax.legend(ncol=3, fontsize=6)
    save(fig, path, show)
    return fig


def plot_anomalies(signals, anom_ids, normal_ids, worst, features, ncols=3, path=None, show=False):
    nrows = -(-len(anom_ids) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.75 * nrows), squeeze=False)

    for ax, id in zip(axes.ravel(), anom_ids):
        j = worst[id]
        for nid in normal_ids:
            t, vals = signals[nid]
            ax.plot(t, vals[:, j], color="gray", lw=0.8)

        t, vals = signals[id]
        ax.plot(t, vals[:, j], color="red", lw=1.5)
        ax.set_title(f"seq_id {id} | {t[-1]:.1f} s\n{features[j]}", fontsize=9)
        ax.grid(alpha=0.3)
    
    for ax in axes.ravel()[len(anom_ids):]:
        ax.set_visible(False)

    fig.tight_layout()
    save(fig, path, show)
    return fig


        
        
    
    