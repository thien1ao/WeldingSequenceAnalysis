from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from util import load_models, reconstruction_items, robust_z, find_runs, load_all_sequences

ROOT = Path(__file__).parent


def save(fig, path, show):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_reconstructions(seqs, path=None, show=False):
    fig, axes = plt.subplots(3, 3, figsize=(14, 9), squeeze=False)

    for ax, seq in zip(axes.ravel(), seqs):
        t = np.linspace(0, 1, len(seq["signal"]))
        
        for curve in seq["normal"]:
            ax.plot(t, curve, color="gray", lw=0.6, alpha=0.5)

        ax.plot(t, seq["signal"], color="red", lw=2, label="Sequence")
        ax.plot(t, seq["recon"], color="blue", lw=2, ls="--", label="Reconstruction")

        z = f" | z = {seq['z']:.1f}" if "z" in seq else ""
        ax.set_title(f"seq {seq['seq_id']}{z}", loc="left", fontsize=8)
        ax.set_xlabel("t")
        ax.grid(alpha=0.5, ls=":", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes.ravel()[len(seqs):]:
        ax.set_visible(False)

    axes[0, 0].legend(fontsize=7, frameon=False)

    fig.tight_layout()
    save(fig, path, show)
    return fig


def plot_curves_overview(histories, path=None, show=False):
    latents = sorted({lat for _, lat in histories})
    ns = sorted({n for n, _ in histories})

    colors = dict(zip(latents, ["#257de0", "#f47230", "#00b894", "#6a4ce2"]))
    styles = dict(zip(ns, [":", "-", "--", "-."]))
    panels = [("train", "Train"), ("val_median", "Validation(Median)"), ("val", "Validation(Mean)")]

    fig, axes = plt.subplots(1, len(panels), figsize=(10, 3.5), sharex=True)
    for ax, (key, title) in zip(axes, panels):
        for (n, lat), hist in sorted(histories.items()):
            curves = np.array([h[key] for h in hist.values()])
            x = np.arange(1, curves.shape[1] + 1)
            ax.fill_between(x, curves.min(0), curves.max(0), color=colors[lat], alpha=0.12, lw=0)
            ax.plot(x, curves.mean(0), color=colors[lat], ls=styles[n], lw=1.6, label=f"N={n}, latent={lat}")

        ax.set(yscale="log", xlabel="Epoche", title=title)
        ax.grid(ls=":", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("MSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)

    fig.tight_layout(rect=(0, 0.15, 1, 1))
    save(fig, path, show)
    return fig


def plot_all(cfg, show=True):
    ev, seeds = cfg["evaluation"], cfg["training"]["seeds"]
    out = ROOT / ev["output_dir"]
    runs = find_runs(ROOT / cfg["training"]["output_dir"], seeds)
    if not runs:
        raise Exception()

    histories = {(n, lat): json.load(open(d / "history.json")) for n, lat, d in runs}
    plot_curves_overview(histories, path=out / "curves.png", show=show)

    n, latent = ev["best_run"]["n_samples"], ev["best_run"]["latent"]
    run_dir = next((d for rn, rl, d in runs if (rn, rl) == (n, latent)), None)
    if run_dir is None:
        raise Exception()

    models = load_models(run_dir, seeds)
    X, ids, _, features = load_all_sequences(cfg, n)

    z = robust_z(np.mean([m.MSE(X) for m in models], 0))
    top = np.argsort(-z)[:ev["n_reconstructions"]]

    items = reconstruction_items(models, X, ids, features, [int(ids[i]) for i in top], z)
    plot_reconstructions(items, path=out / f"signals_N{n}_latent{latent}.png", show=show)