import os
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import polars as pl
from sklearn.preprocessing import StandardScaler

import config

EIN = config.EIN


def conv_ae_preprocess(df, features, N, validation_frac, seed):
    df_np = df.to_numpy(dtype=float)
    data = df_np.reshape(df_np.shape[0], len(features), N)

    perm = np.random.default_rng(seed).permutation(df_np.shape[0])
    n_val = int(validation_frac * df_np.shape[0])
    train_idx, val_idx = perm[n_val:], perm[:n_val]

    mu = data[train_idx].mean((0,2), keepdims=True)
    sigma = data[train_idx].std((0,2), keepdims=True) + 1e-8

    X = torch.tensor((data - mu) / sigma, dtype=torch.float32)
    X_train, X_val = X[train_idx], X[val_idx]

    return X_train, X_val, df.index.to_numpy(), mu, sigma


def assign_sequence_ids(lf, features):
    lf_assigned = lf.select("Time", EIN, *features)
    lf_assigned = lf_assigned.with_columns(seq_id=(pl.col(EIN) & ~pl.col(EIN).shift(fill_value=False)).cum_sum() - 1)
    lf_assigned = lf_assigned.filter(pl.col(EIN))
    return lf_assigned.select("Time", "seq_id", *features)


def normalize(lf, schema):
    features = np.array([col for col in schema.keys() if col not in ("Time", EIN)])
    lf_features = lf.select(features).collect(engine="streaming").to_numpy()

    scaler = StandardScaler().fit(lf_features)
    mask = np.isfinite(scaler.var_) & (scaler.var_ > 0)
    features = features[mask]
    means, stds = scaler.mean_[mask], scaler.scale_[mask]

    normalized = lf.with_columns([(pl.col(c) - mean) / std for c, mean, std in zip(features, means, stds)])

    return normalized, features, means, stds


def resample(t, features, N):
    t_lin = np.linspace(0, t[-1], N)
    out = np.zeros((features.shape[1], N))

    for j in range(features.shape[1]):
        mask = np.isfinite(features[:, j])
        if mask.any():
            out[j] = np.interp(t_lin, t[mask], features[mask, j])

    return out


def build_feature_matrix(sequences, features, N):
    features = list(features)
    data = sequences.sort("seq_id", "Time").collect(engine="streaming")
    groups = data.partition_by("seq_id", maintain_order=True)
    out = np.empty((len(groups), len(features) * N))
    ids = []

    for i, seq in enumerate(groups):
        t = (seq["Time"] - seq["Time"][0]).dt.total_milliseconds().to_numpy()
        features_i = seq.select(features).cast(pl.Float64).to_numpy()
        out[i] = resample(t, features_i, N).ravel()
        ids.append(seq["seq_id"][0])

    return out, ids


def build_dataframe(sequences, features, N, cache=True):
    cache_path = Path(config.CACHE_DIR) / f"X_N{N}.parquet"

    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    feature_matrix, ids = build_feature_matrix(sequences, features, N)
    cols_renamed = [f"{feature}_t_{i}" for feature in features for i in range(N)]

    df = pd.DataFrame(feature_matrix, index=pd.Index(ids, name="seq_id"), columns=cols_renamed)

    if cache:
        os.makedirs(config.CACHE_DIR, exist_ok=True)
        df.to_parquet(cache_path)

    return df
