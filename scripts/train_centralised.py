"""Centralised upper bound: the same model trained on ALL the training data in one place.

No federated learning, no attackers, no workload: this is the best the model can do
when nothing is split across fog nodes. The FL results can then be read against it
("the proposed method reaches X, against Y when all data is in one place").

Same network, learning rate, batch size and optimiser as the fog nodes (the same
bcfl.model.train function, one epoch at a time), tested on the same test set after
every epoch. The reported score is the LAST epoch's, not the best one: picking the
best epoch by looking at the test set would quietly inflate the number.

Usage:
    python scripts/train_centralised.py --config configs/edgeiiot_baseline.yaml
    python scripts/train_centralised.py --epochs 20 --seeds 0 1 2 --out results/centralised
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from bcfl.config import apply_overrides, load_config
from bcfl.data import ArrayDataset, get_test_loader, load_dataset
from bcfl.model import build_model, get_device, test, train


def full_train_loader(config):
    """Every training row in one loader (copied into RAM once, about 0.5 GB)."""
    train_set, _ = load_dataset(config["data"]["dataset"], config["data"]["data_dir"])
    if not isinstance(train_set, ArrayDataset):
        raise SystemExit("This script is for the Edge-IIoTset (prepared .npy files).")
    all_rows = TensorDataset(
        torch.from_numpy(np.array(train_set.X)),
        torch.from_numpy(np.array(train_set.y)),
    )
    return DataLoader(all_rows, batch_size=config["training"]["batch_size"], shuffle=True)


def train_one_seed(config, seed, epochs, train_loader, test_loader, device):
    torch.manual_seed(seed)                 # same starting weights and shuffling for a seed
    model = build_model(config)
    rows = []
    for epoch in range(1, epochs + 1):
        started = time.time()
        train_loss = train(model, train_loader, epochs=1,
                           learning_rate=config["training"]["learning_rate"], device=device)
        result = test(model, test_loader, device)
        rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "test_accuracy": result["accuracy"],
            "test_loss": result["loss"],
            "test_macro_f1": result["macro_f1"],
            "seconds": time.time() - started,
        })
        print(f"seed {seed} epoch {epoch:>2}: macro-F1 {result['macro_f1']:.4f}, "
              f"accuracy {result['accuracy']:.4f}, {rows[-1]['seconds']:.0f} s")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/edgeiiot_baseline.yaml")
    parser.add_argument("--set", action="append", default=[], dest="overrides",
                        help="override a config value, e.g. --set data.data_dir=./data/edgeiiot")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default="results/centralised")
    args = parser.parse_args()

    config = apply_overrides(load_config(args.config), args.overrides)
    os.makedirs(args.out, exist_ok=True)
    device = get_device(config["training"]["device"])
    train_loader = full_train_loader(config)
    test_loader = get_test_loader(config)

    finals = []
    for seed in args.seeds:
        history = train_one_seed(config, seed, args.epochs, train_loader, test_loader, device)
        history.to_csv(os.path.join(args.out, f"seed{seed}.csv"), index=False)
        last = history.iloc[-1]
        finals.append({"seed": seed, "macro_f1": last["test_macro_f1"], "accuracy": last["test_accuracy"]})

    finals = pd.DataFrame(finals)
    lines = [
        "# Centralised upper bound\n",
        f"Same MLP, all training data, {args.epochs} epochs, seeds {args.seeds}; "
        "scores after the last epoch.\n",
        "| Measure | Mean | ± sd |",
        "|---|---|---|",
        f"| Macro-F1 | {finals['macro_f1'].mean():.3f} | {finals['macro_f1'].std():.3f} |",
        f"| Accuracy | {finals['accuracy'].mean():.3f} | {finals['accuracy'].std():.3f} |",
    ]
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
