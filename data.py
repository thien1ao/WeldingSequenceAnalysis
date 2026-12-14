import os
import re
from pathlib import Path
import glob

import numpy as np
import torch
import pandas as pd
import polars as pl
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent


def numeric_features(schema, EIN):
    return [c for c, t in schema.items() if c not in ("Time", EIN) and t.is_numeric()]


def load_signals(sequences, seq_ids, features):
    ids = [i for i in seq_ids]
    df = sequences.filter(pl.col("seq_id").is_in(ids)).sort("seq_id", "Time").collect(engine="streaming")
    out = {}

    for seq in df.partition_by("seq_id", maintain_order=True):
          t = (seq["Time"] - seq["Time"][0]).dt.total_milliseconds().to_numpy() / 1000
          out[seq["seq_id"][0]] = (t, seq.select(features).cast(pl.Float64).to_numpy())
    return out
    

def assign_sequence_ids(lf, features, EIN):
    lf_assigned = lf.select("Time", EIN, *features)
    lf_assigned = lf_assigned.with_columns(seq_id=(pl.col(EIN) & ~pl.col(EIN).shift(fill_value=False)).cum_sum() - 1)
    lf_assigned = lf_assigned.filter(pl.col(EIN))
    return lf_assigned.select("Time", "seq_id", *features)


def normalize(lf, features):
    features = np.array(features)
    lf_features = lf.select(features).collect(engine="streaming").to_numpy()

    scaler = StandardScaler().fit(lf_features)
    mask = np.isfinite(scaler.var_) & (scaler.var_ > 0)
    features = features[mask]
    means, stds = scaler.mean_[mask], scaler.scale_[mask]

    normalized = lf.with_columns([(pl.col(c) - mean) / std for c, mean, std in zip(features, means, stds)])

    return normalized, features.tolist(), means, stds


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


def build_dataframe(sequences, features, N, cache_dir="cache", cache=True):
    cache_path = Path(cache_dir) / f"X_N{N}.parquet"

    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    feature_matrix, ids = build_feature_matrix(sequences, features, N)
    cols_renamed = [f"{feature}_t_{i}" for feature in features for i in range(N)]

    df = pd.DataFrame(feature_matrix, index=pd.Index(ids, name="seq_id"), columns=cols_renamed)

    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        df.to_parquet(cache_path)

    return df


def build_dataset(data_cfg, pp_cfg):
    N = pp_cfg["n_samples"]
    cache_path = Path(data_cfg["cache_dir"]) / f"X_N{N}.parquet"

    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        features = list(dict.fromkeys(c.rsplit("_t_", 1)[0] for c in df.columns))
        return df, features

    files = sorted(glob.glob(data_cfg["data_glob"]))
    if not files:
        raise FileNotFoundError(f'no files in {data_cfg["data_glob"]}')

    EIN = data_cfg["ein"]
    lf = pl.scan_parquet(files)
    features = numeric_features(lf.collect_schema(), EIN)

    seq = assign_sequence_ids(lf, features, EIN)
    seq, features, _, _ = normalize(seq, features)

    df = build_dataframe(seq, features, N, cache_dir=data_cfg["cache_dir"])
    return df, features


def conv_ae_preprocess(df, features, N, validation_frac, seed):
    df_np = df.to_numpy(dtype=float)
    data = df_np.reshape(df_np.shape[0], len(features), N)

    perm = np.random.default_rng(seed).permutation(df_np.shape[0])
    n_val = int(validation_frac * df_np.shape[0])
    train_idx, val_idx = perm[n_val:], perm[:n_val]

    mu = data[train_idx].mean((0, 2), keepdims=True)
    sigma = data[train_idx].std((0, 2), keepdims=True)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)

    X = torch.tensor((data - mu) / sigma, dtype=torch.float32)
    X_train, X_val = X[train_idx], X[val_idx]

    return X_train, X_val, df.index.to_numpy(), mu, sigma