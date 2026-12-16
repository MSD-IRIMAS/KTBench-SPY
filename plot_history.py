import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docopt import docopt

DATASET_ORDER = ["first_attempt", "expert", "success", "three_stars"]
COLORS = {"train": "#1f77b4", "val": "#d62728"}


def load_histories(hist_dir):
    """{model: {dataset: [history, ...]}} for every fold/run file."""
    histories = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(hist_dir, "*.json"))):
        with open(path) as f:
            h = json.load(f)
        histories[h["model"]][h["dataset"]].append(h)
    return histories


def curves(runs, split, metric):
    """
    (epochs, mean, std) over the runs. With early stopping the runs have different lengths:
    at each epoch, the mean is taken over the runs still training at that epoch.
    """
    n = max(len(r["epoch"]) for r in runs)
    values = np.full((len(runs), n), np.nan)
    for i, r in enumerate(runs):
        values[i, :len(r[split])] = [e[metric] for e in r[split]]
    return np.arange(1, n + 1), np.nanmean(values, axis=0), np.nanstd(values, axis=0)


def plot_model(model, per_dataset, out_path):
    datasets = [d for d in DATASET_ORDER if d in per_dataset] + \
               sorted(d for d in per_dataset if d not in DATASET_ORDER)
    fig, axes = plt.subplots(len(datasets), 2, figsize=(11, 3.2 * len(datasets)), squeeze=False)

    for row, dataset in enumerate(datasets):
        runs = per_dataset[dataset]
        # epoch kept by early stopping (mean over folds x runs); fallback: lowest mean val loss
        kept = [r["best_epoch"] for r in runs if "best_epoch" in r]
        if kept:
            best_epoch = float(np.mean(kept))
        else:
            _, val_loss, _ = curves(runs, "val", "loss")
            best_epoch = int(np.argmin(val_loss)) + 1

        for col, (metric, label) in enumerate([("loss", "Loss (BCE)"), ("auc", "AUC")]):
            ax = axes[row, col]
            for split in ("train", "val"):
                x, mean, std = curves(runs, split, metric)
                ax.plot(x, mean, color=COLORS[split], marker="o", markersize=3,
                        label="train" if split == "train" else "validation")
                ax.fill_between(x, mean - std, mean + std, color=COLORS[split], alpha=0.15)
            ax.axvline(best_epoch, color="grey", linestyle=":", linewidth=1,
                       label=f"kept epoch (mean {best_epoch:.1f})")
            ax.set_title(f"{dataset} - {label}  (n={len(runs)} folds x runs)", fontsize=10)
            ax.set_xlabel("epoch")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.legend(fontsize=8)

    fig.suptitle(f"{model} - training history", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    args = docopt(__doc__)
    hist_dir = os.path.join("results", args["--config"], "history")
    histories = load_histories(hist_dir)
    if not histories:
        raise FileNotFoundError(f"No history in {hist_dir}. Run 'python3 n_runs.py ... --history' first.")

    models = sorted(histories) if args["--models"] == "all found" else args["--models"].split(",")
    out_dir = os.path.join(hist_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    for model in models:
        if model not in histories:
            print(f"  [skip] no history for {model}")
            continue
        per_dataset = histories[model]
        if args["--datasets"] != "all found":
            per_dataset = {d: per_dataset[d] for d in args["--datasets"].split(",") if d in per_dataset}
        out_path = os.path.join(out_dir, f"{model}_history.png")
        plot_model(model, per_dataset, out_path)
        print(f"  {model} -> {out_path}")


if __name__ == "__main__":
    main()
