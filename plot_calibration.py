import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docopt import docopt

MODELS = ['RNN', 'LSTM', 'SAKT', 'FCN', 'DKVMN', 'DKTPlus', 'KQN']
DATASETS = ['first_attempt', 'expert', 'success', 'three_stars']
# fixed categorical order (one hue per model, never cycled)
COLORS = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
MARKERS = dict(zip(MODELS, ["o", "s", "^", "D", "v", "P", "X"]))
TEXT2 = "#666666"


def load(config):
    out = {}
    cfg_dir = os.path.join("results", config)
    for m in MODELS:
        path = os.path.join(cfg_dir, f"{m}_summary.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for rec in json.load(f):
                if "calibration_bins" in rec:
                    out[(m, rec["dataset"])] = rec
    return out


def style(ax):
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8)


def reliability(recs, split, min_count, out_path):
    datasets = [d for d in DATASETS if any(k[1] == d for k in recs)]
    models = [m for m in MODELS if any(k[0] == m for k in recs)]
    fig = plt.figure(figsize=(11, 5.2 * ((len(datasets) + 1) // 2)))
    outer = fig.add_gridspec((len(datasets) + 1) // 2, 2, hspace=0.35, wspace=0.22)

    for i, ds in enumerate(datasets):
        inner = outer[i // 2, i % 2].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.08)
        ax, axh = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        ax.plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=1, label="perfect calibration")
        for m in models:
            rec = recs.get((m, ds))
            if rec is None:
                continue
            b = rec["calibration_bins"][split]
            count = np.array(b["count"], dtype=float)
            ok = count >= min_count
            mean_pred = np.array(b["sum_pred"])[ok] / count[ok]
            obs = np.array(b["sum_true"])[ok] / count[ok]
            pre = "" if split == "test" else "val_"
            ax.plot(mean_pred, obs, color=COLORS[m], marker=MARKERS[m], markersize=5, linewidth=1.6,
                    label=f"{m}  (ECE {rec[f'avg_{pre}ece']:.3f})")
            share = count / count.sum()
            centers = (np.arange(b["n_bins"]) + 0.5) / b["n_bins"]
            axh.plot(centers, share, color=COLORS[m], marker=MARKERS[m], markersize=3, linewidth=1)
        rate = next(r[f"avg_{'' if split == 'test' else 'val_'}pos_rate"] for k, r in recs.items() if k[1] == ds)
        ax.set_title(f"{ds}  ({split}, positive rate {rate:.2f})", fontsize=10)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), axh.set_xlim(0, 1)
        ax.set_ylabel("observed success rate", color=TEXT2, fontsize=9)
        ax.set_xticklabels([])
        axh.set_ylabel("share", color=TEXT2, fontsize=8)
        axh.set_xlabel("predicted probability", color=TEXT2, fontsize=9)
        style(ax), style(axh)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle(f"Reliability diagrams - {os.path.basename(os.path.dirname(os.path.dirname(out_path)))} ({split})",
                 fontsize=12)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def metrics_grid(recs, split, out_path):
    datasets = [d for d in DATASETS if any(k[1] == d for k in recs)]
    models = [m for m in MODELS if any(k[0] == m for k in recs)]
    cols = [("auc", "AUC (higher = better)"), ("bce", "BCE (lower = better)"),
            ("brier", "Brier (lower = better)"), ("ece", "ECE (lower = better)")]
    pre = "" if split == "test" else "val_"
    fig, axes = plt.subplots(len(datasets), len(cols), figsize=(13, 0.5 + 2.3 * len(datasets)), squeeze=False)
    for r, ds in enumerate(datasets):
        for c, (k, title) in enumerate(cols):
            ax = axes[r, c]
            ys, vals = [], []
            for y, m in enumerate(models):
                rec = recs.get((m, ds))
                if rec is None:
                    continue
                mu, sd = rec[f"avg_{pre}{k}"], rec[f"std_{pre}{k}"]
                ax.errorbar(mu, y, xerr=sd, fmt=MARKERS[m], color=COLORS[m], markersize=6, capsize=2, linewidth=1)
                ys.append(y), vals.append(mu)
            ax.set_yticks(range(len(models)))
            ax.set_yticklabels(models if c == 0 else [], fontsize=8)
            ax.invert_yaxis()
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(ds, fontsize=10)
            style(ax)
    fig.suptitle(f"Mean ± std over folds x runs ({split}). Compare models within a row only.", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = docopt(__doc__)
    recs = load(args["--config"])
    if not recs:
        raise FileNotFoundError(f"No summary with calibration metrics in results/{args['--config']}/ "
                                f"(run n_runs.py with the current version first).")
    out_dir = os.path.join("results", args["--config"], "calibration")
    os.makedirs(out_dir, exist_ok=True)
    split = args["--split"]
    reliability(recs, split, int(args["--min_count"]), os.path.join(out_dir, f"reliability_{split}.png"))
    metrics_grid(recs, split, os.path.join(out_dir, f"metrics_{split}.png"))
    print(f"  calibration figures -> {out_dir}/")


if __name__ == "__main__":
    main()
