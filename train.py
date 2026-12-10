import glob
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

import data
from model import ConvAE

ROOT = Path(__file__).parent


def load_config(path=ROOT / "config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_dataset(data_cfg, pp_cfg):
    files = sorted(glob.glob(data_cfg["data_glob"]))
    if not files:
        raise FileNotFoundError(f"no files match {data_cfg['data_glob']}")

    ein = data_cfg["ein"]
    lf = pl.scan_parquet(files)
    features = data.numeric_features(lf.collect_schema(), ein)

    sequences = data.assign_sequence_ids(lf, features, ein)
    sequences, features, means, stds = data.normalize(sequences, features)

    df = data.build_dataframe(sequences, features, pp_cfg["n_samples"], cache_dir=data_cfg["cache_dir"])
    return df, features


def train_ae(X_train, X_val, model_cfg, train_cfg, seed, device):
    torch.manual_seed(seed)

    model = ConvAE(n_features=X_train.shape[1], **model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    loader = torch.utils.data.DataLoader(X_train, batch_size=train_cfg["batch_size"], shuffle=True)
    X_val = X_val.to(device)

    hist = {"train": [], "val": [], "val_median": []}
    for epoch in range(train_cfg["epochs"]):
        model.train()
        total = 0.0
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad()
            loss = ((model(batch) - batch) ** 2).mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)

        val_err = model.MSE(X_val)
        hist["train"].append(total / len(X_train))
        hist["val"].append(float(val_err.mean()))
        hist["val_median"].append(float(np.median(val_err)))
        sched.step(hist["val_median"][-1])

    return model, hist


def main():
    cfg = load_config()
    data_cfg, pp_cfg = cfg["data"], cfg["preprocessing"]
    model_cfg, train_cfg = cfg["model"], cfg["training"]

    assert pp_cfg["n_samples"] % 4 == 0, "n_samples must be divisible by 4 (two pooling layers)"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / train_cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    df, features = build_dataset(data_cfg, pp_cfg)
    X_train, X_val, seq_ids, mu, sigma = data.conv_ae_preprocess(
        df, features, pp_cfg["n_samples"], pp_cfg["validation_frac"], pp_cfg["random_state"])
    print(f"{len(seq_ids)} sequences, {len(features)} features: train {len(X_train)}, val {len(X_val)}, device {device}")

    # needed later to apply the models to new data
    np.savez(out_dir / "preprocessing.npz", mu=mu, sigma=sigma, features=np.array(features))

    histories = {}
    for seed in range(train_cfg["seeds"]):
        model, hist = train_ae(X_train, X_val, model_cfg, train_cfg, seed, device)
        model.save(out_dir / f"conv_ae_seed{seed}.pt")
        histories[seed] = hist
        print(f"seed {seed}: train {hist['train'][-1]:.4f}, val {hist['val'][-1]:.4f}, "
              f"val median {hist['val_median'][-1]:.4f}")

    with open(out_dir / "history.json", "w") as f:
        json.dump(histories, f)


if __name__ == "__main__":
    main()
