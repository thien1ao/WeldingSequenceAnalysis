from pathlib import Path
import numpy as np
import pandas as pd
import torch

from model import ConvAE
from data import conv_ae_preprocess

ROOT = Path(__file__).parent


def load_models(run_dir, seeds):
    return [ConvAE.load(run_dir / f"conv_ae_seed{s}.pt") for s in range(seeds)]


def N_latent_to_string(N, latent):
    return f"N={N}, latent={latent}"


def robust_z(mse):
    log_mse = np.log(mse)
    return (log_mse - np.median(log_mse)) / (1.4826 * np.median(np.abs(log_mse - np.median(log_mse))))


def robust_threshold(mse, threshold):
    log_mse = np.log(mse)
    return np.exp(np.median(log_mse) + threshold * 1.4826 * np.median(np.abs(log_mse - np.median(log_mse))))


def find_runs(runs_dir, seeds):
    runs = []
    for d in runs_dir.glob("N_*/models_latent*"):
        if all((d / f"conv_ae_seed{s}.pt").exists() for s in range(seeds)):
            n = int(d.parent.name.split("_")[1])
            latent = int(d.name.split("latent")[1])
            runs.append((n, latent, d))
    return sorted(runs)


def jaccard(a, b):
    return len(a & b) / len(a | b)


def summarize_configuration(MSE_matrix, is_val, threshold):
    score = MSE_matrix.mean(axis=0)
    flagged_per_seed = [set(np.flatnonzero(robust_z(MSE) > threshold)) for MSE in MSE_matrix]
    jacard_scores = []

    for i in range(len(flagged_per_seed)):
        for j in range(i+1, len(flagged_per_seed)):
            jacard_scores.append(jaccard(flagged_per_seed[i], flagged_per_seed[j]))

    stats = {"val_median": np.median(score[is_val]), 
                  "n_flagged": int((robust_z(score) > threshold).sum()), "jaccard": jacard_scores}

    return stats


def reconstruction_items(models, X, ids, features, seq_ids, z, n_normal=40):
    F = np.mean([m.MSE_feature(X) for m in models], 0)
    normal = np.argsort(np.abs(robust_z(F.mean(1))))[:n_normal]
    row = {int(i): r for r, i in enumerate(ids)}

    items = []
    for sid in seq_ids:
        curr = row[sid]
        largest_idx = int(np.argmax(F[curr]))

        with torch.no_grad():
            recon = np.mean([m(X[curr:curr + 1])[0, largest_idx].numpy() for m in models], 0)

        items.append({"seq_id": sid, "z": z[curr], "signal": X[curr, largest_idx].numpy(), "recon": recon,
                      "normal": X[normal, largest_idx].numpy()})
    return items


def load_all_sequences(cfg, n):
    pp = cfg["preprocessing"]
    val_frac = pp["validation_frac"]
    rnd_state = pp["random_state"]

    cache_path = ROOT / cfg["data"]["cache_dir"] / f"X_N{n}.parquet"
    df = pd.read_parquet(cache_path)

    features = pd.Index(df.columns).str.split("_t_").str[0].unique().tolist()
    X_train, X_val, ids, _, _ = conv_ae_preprocess(df, features, n, val_frac, rnd_state)

    perm = np.random.default_rng(rnd_state).permutation(len(df))

    n_val = int(val_frac * len(df))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    X = torch.empty(len(df), *X_train.shape[1:], dtype=X_train.dtype)
    X[train_idx] = X_train
    X[val_idx] = X_val

    is_val = np.zeros(len(df), dtype=bool)
    is_val[val_idx] = True

    return X, ids, is_val, features