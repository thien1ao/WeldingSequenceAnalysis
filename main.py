from pathlib import Path
import yaml
import train
from plot_manager import plot_curves

ROOT = Path(__file__).parent


def load_config(path=ROOT / "config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()
    results = train.run(cfg)
    plot_curves(results, path=ROOT/ "assets" / "results.png")


if __name__ == "__main__":
    main()
    

    