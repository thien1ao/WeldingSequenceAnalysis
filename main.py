import hydra
from omegaconf import DictConfig, OmegaConf

import train
from plot_manager import plot_all


@hydra.main(config_path=".", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    cfg = OmegaConf.to_container(cfg, resolve=True)

    if cfg["mode"] in ("train", "all"):
        train.run(cfg)
    if cfg["mode"] in ("plot", "all"):
        plot_all(cfg, show=cfg["show"])


if __name__ == "__main__":
    main()
