from pathlib import Path
import numpy as np
import torch
import json
from tqdm import tqdm

from model import ConvAE
import data

ROOT = Path(__file__).parent


def train(X_train, X_val, model_cfg, train_cfg, seed, device):
    torch.manual_seed(seed)
    model = ConvAE(n_features=X_train.shape[1], **model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=train_cfg["factor"], patience=train_cfg["patience"])
    loader = torch.utils.data.DataLoader(X_train, batch_size=train_cfg["batch_size"], shuffle=True)
    X_val = X_val.to(device)

    hist = {"train": [], "val": [], "val_median": []}
    bar = tqdm(range(train_cfg["epochs"]), desc=f"seed {seed}", unit="ep")

    for epoch in bar:
        model.train()
        total = 0.0
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad()
            loss = ((model(batch) - batch)**2).mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)

        val_err = model.MSE(X_val)
        hist["train"].append(total / len(X_train))
        hist["val"].append(float(val_err.mean()))
        hist["val_median"].append(float(np.median(val_err)))
        scheduler.step(hist["val_median"][-1])

        bar.set_postfix(train=f"{hist['train'][-1]:.4f}", val_med=f"{hist['val_median'][-1]:.4f}",
                            lr=f"{opt.param_groups[0]['lr']:.0e}")

    return model, hist


def run(cfg):
    data_cfg, pp_cfg = cfg["data"], cfg["preprocessing"]
    model_cfg, train_cfg = cfg["model"], cfg["training"]
    assert pp_cfg["n_samples"] % 4 == 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / train_cfg["output_dir"] / f"N_{pp_cfg['n_samples']}" / f"models_latent{model_cfg['latent']}"
    out_dir.mkdir(parents=True, exist_ok=True) 

    df, features = data.build_dataset(data_cfg, pp_cfg)
    X_train, X_val, seq_ids, mu, sigma = data.conv_ae_preprocess(df, features, pp_cfg["n_samples"],
                                                             pp_cfg["validation_frac"], pp_cfg["random_state"])

    np.savez(out_dir / "preprocessing.npz", mu=mu, sigma=sigma, features=np.array(features))

    results =  {}
    for seed in range(train_cfg["seeds"]):
        model, hist = train(X_train, X_val, model_cfg, train_cfg, seed, device)
        model.save(out_dir /  f"conv_ae_seed{seed}.pt")
        results[seed] = hist
        print(f"seed {seed}: train {hist['train'][-1]:.4f} | val {hist['val'][-1]:.4f} | \
                                            val median {hist['val_median'][-1]:.4f}")

    with open(out_dir / "history.json", "w") as f:
        json.dump(results, f)

    return results