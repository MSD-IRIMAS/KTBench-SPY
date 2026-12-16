"""
Usage:
    n_runs.py --hidden=<h> [options]

Options:
    --lr=<float>          learning rate        [default: 0.001]
    --bs=<int>            batch size           [default: 64]
    --seed=<int>          random seed          [default: 59]
    --epochs=<int>        maximum number of epochs [default: 50]
    --patience=<int>      early stopping: stop after <patience> epochs without improvement
                          of the validation loss, keep the best epoch's weights (0 = off) [default: 5]
    --min_delta=<float>   minimum decrease of the validation loss counted as an improvement [default: 0.0001]
    --cuda=<int>          GPU id               [default: 0]
    --hidden=<int>        hidden state dim     [default: 128]
    --layers=<int>        RNN layers           [default: 1]
    --heads=<int>         transformer heads    [default: 8]
    --dropout=<float>     dropout rate         [default: 0.1]
    --runs=<int>          runs per fold        [default: 5]
    --q_matrix=<choice>   q-matrix config      [default: none]
    --behavior            include behavior features
    --history             record train/validation loss and AUC after each epoch
                          (results/<config>/history/, plot with plot_history.py)
    --model=<str>         model filter         
    --dataset=<str>       dataset filter       
    --compare             compare saved results and exit
    --results_dir=<dir>   where training outputs are written ([dir]/<config>/...) [default: results]

Valid q_matrix choices: none, spy, piaf, both
"""

import os
import sys

_BASE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_BASE, 'load_data'))
sys.path.insert(0, os.path.join(_BASE, 'evaluations'))
sys.path.insert(0, os.path.join(_BASE, 'models'))

import copy
import json
import random
import time

import numpy as np
import torch
from torch.optim.adam import Adam
from docopt import docopt

from dataloader import getDataLoader         
from evaluation import lossFunc             
from evaluation import test_epoch, train_epoch, evaluate_epoch
from RNNModel import LSTMModel, RNNModel    
from SAKTModel import SAKTModel             
from FCNModel import FCNModel               
from DKVMNModel import DKVMNModel           
from DKTPlusModel import DKTPlusModel       
from KQNModel import KQN                    

import csv


# Metrics computed on validation and test for every fold x run (see evaluation.performance)
SCALAR_METRICS = ['auc', 'accuracy', 'f1', 'bce', 'brier', 'ece', 'mean_pred', 'pos_rate']

ALL_MODELS = ["RNN", "LSTM", "SAKT", "FCN", "DKVMN", "DKTPlus", "KQN"]

ALL_DATASETS = ["first_attempt", "expert", "success", "three_stars"]

def setup_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_question_ids(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    q_ids = []
    for i in range(0, len(lines), 3):
        try:
            n_steps = int(lines[i].strip())
            q_ids.append([int(q) for q in lines[i + 1].strip().split(',') if q.strip()][:n_steps])
        except ValueError:
            continue
    return q_ids


def create_model(model_type, questions, input_dim, hidden, layers, heads, dropout, length, device):
    compressed = questions > 1000

    if model_type == 'RNN':
        return RNNModel(input_dim, hidden, layers, questions, device), compressed
    elif model_type == 'LSTM':
        return LSTMModel(input_dim, hidden, layers, questions, device), compressed
    elif model_type == 'SAKT':
        return SAKTModel(heads, length, hidden, questions, dropout, input_dim=input_dim), compressed
    elif model_type == 'FCN':
        return FCNModel(input_dim, hidden, layers, questions, device), compressed
    elif model_type == 'DKVMN':
        return DKVMNModel(input_dim, questions, 50, questions, device), compressed
    elif model_type == 'DKTPlus':
        if compressed:
            raise NotImplementedError("DKT+ regularization needs the one-hot encoding (questions <= 1000)")
        # Yeung & Yeung (2018) values
        return DKTPlusModel(input_dim, hidden, layers, questions, device,
                            lambda_r=0.10, lambda_w1=0.003, lambda_w2=3.0), compressed
    elif model_type == 'KQN':
        return KQN(input_dim=input_dim, n_skills=questions,
                   n_hidden=hidden, n_rnn_hidden=hidden,
                   n_mlp_hidden=hidden, n_rnn_layers=layers,
                   rnn_type='lstm', device=device), compressed
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def load_saved_model(path, device='cpu'):
    """
    Rebuild a model saved by n_runs.py (results/<config>/models/<Model>_<dataset>.pt).
    Returns (model in eval mode, checkpoint dict with the metadata: fold, run, epoch, val/test metrics...).

        from n_runs import load_saved_model
        model, info = load_saved_model("results/baseline/models/RNN_success.pt")
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    a = checkpoint["model_args"]
    model, _ = create_model(a["model_type"], a["questions"], a["input_dim"], a["hidden"], a["layers"],
                            a["heads"], a["dropout"], a["length"], device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def load_q_matrix(path):
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        q_ids = []
        for cols in reader:
            if not cols or cols[0].strip() == '':
                continue
            q_id = int(cols[0])
            skills = [int(x) if x.strip() else 0 for x in cols[1:]]
            q_ids.append(q_id)
            rows.append(skills)

    n_skills = len(rows[0]) if rows else 0
    q_matrix = np.zeros((max(q_ids) + 1, n_skills), dtype=np.float32)
    for q_id, skills in zip(q_ids, rows):
        q_matrix[q_id] = skills
    return q_matrix


def build_q_matrices(q_matrix_choice):
    if q_matrix_choice == 'none':
        return []

    q_matrices = []
    if q_matrix_choice in ('spy', 'both'):
        q_matrices.append(load_q_matrix(os.path.join(_BASE, 'processed_data', 'q_matrix_spy.csv')))
    if q_matrix_choice in ('piaf', 'both'):
        q_matrices.append(load_q_matrix(os.path.join(_BASE, 'processed_data', 'q_matrix_piaf.csv')))
    return q_matrices


def main():
    args = docopt(__doc__)
    lr           = float(args['--lr'])
    bs           = int(args['--bs'])
    seed         = int(args['--seed'])
    epochs       = int(args['--epochs'])
    cuda         = args['--cuda']
    hidden       = int(args['--hidden'])
    layers       = int(args['--layers'])
    heads        = int(args['--heads'])
    dropout      = float(args['--dropout'])
    n_runs       = int(args['--runs'])
    q_matrix_arg = args['--q_matrix']
    use_behavior  = args['--behavior']
    compare_only  = args['--compare']
    record_history = args['--history']
    patience       = int(args['--patience'])
    min_delta      = float(args['--min_delta'])
    model_filter = args['--model']
    dataset_filter = args['--dataset']
    results_dir    = args['--results_dir']
    early_stopping = patience > 0

    device = torch.device(f'cuda:{cuda}' if torch.cuda.is_available() else 'cpu')

    if compare_only:
        compare_results()
        return

    valid_choices = ['none', 'spy', 'piaf', 'both']
    if q_matrix_arg not in valid_choices:
        raise ValueError(f"--q_matrix must be one of {valid_choices}")

    q_matrices = build_q_matrices(q_matrix_arg)
    q_feature_dim = sum(mat.shape[1] for mat in q_matrices)
    config_name = 'baseline' if q_matrix_arg == 'none' else f"q_matrix_{q_matrix_arg}"
    if use_behavior:
        config_name += '_behavior'

    # Behavior arrays (one vector per interaction) are written per fold by prepare_data.py
    b_feature_dim = 0
    if use_behavior:
        b_fold0_path = os.path.join(_BASE, 'processed_data', 'success', 'fold0', 'behavior_train.npy')
        if not os.path.exists(b_fold0_path):
            raise FileNotFoundError(
                "Behavior arrays not found. Run 'python3 prepare_data.py' first."
            )
        b_feature_dim = np.load(b_fold0_path).shape[2]

    BASE_DATA = "processed_data"
    if model_filter and model_filter not in ALL_MODELS:
        raise ValueError(f"--model must be one of {ALL_MODELS}")
    if dataset_filter and dataset_filter not in ALL_DATASETS:
        raise ValueError(f"--dataset must be one of {ALL_DATASETS}")

    MODELS = [model_filter] if model_filter else ALL_MODELS
    DATASETS = [dataset_filter] if dataset_filter else ALL_DATASETS

    print(f"Configuration: {config_name} | q_feature_dim={q_feature_dim} | b_feature_dim={b_feature_dim}")

    for model_type in MODELS:
        print(f"\n### Model: {model_type} ###")
        model_results = []

        for dataset in DATASETS:
            dataset_path = os.path.join(BASE_DATA, dataset)
            if not os.path.isdir(dataset_path):
                print(f"  [skip] {dataset_path} not found.")
                continue

            # Folds are fixed on disk by prepare_data.py. Cross-validation on the train set only:
            # fold<k>/train.csv + fold<k>/val.csv = the train set, fold<k>/test.csv = the whole test set.
            fold_dirs = sorted(d for d in os.listdir(dataset_path)
                               if d.startswith('fold') and os.path.isdir(os.path.join(dataset_path, d)))
            if not fold_dirs:
                raise FileNotFoundError(f"No folds in {dataset_path}. Run 'python3 prepare_data.py' first.")
            n_folds = len(fold_dirs)

            # fold0's train + val + test covers all students
            q_ids = (load_question_ids(os.path.join(dataset_path, 'fold0', 'train.csv')) +
                     load_question_ids(os.path.join(dataset_path, 'fold0', 'val.csv')) +
                     load_question_ids(os.path.join(dataset_path, 'fold0', 'test.csv')))
            questions  = max(max(seq) for seq in q_ids) + 1
            max_length = max(len(seq) for seq in q_ids)
            print(f"  Dataset: {dataset} | students={len(q_ids)} | questions={questions} | max_length={max_length}")

            # test metrics (whole test set) + validation metrics (held-out train fold)
            metrics = {k: [] for k in SCALAR_METRICS + ["val_" + m for m in SCALAR_METRICS] +
                       ['best_epoch', 'training_time', 'inference_time', 'model_size']}
            pooled_bins = {}

            # Only one model saved per (config, model, dataset): the best of the n_folds x n_runs
            # trainings, chosen on the VALIDATION AUC (the test set is never used to choose).
            best_saved = {"val_auc": -1.0}
            model_dir  = os.path.join(results_dir, config_name, "models")
            model_path = os.path.join(model_dir, f"{model_type}_{dataset}.pt")
            pred_path  = os.path.join(model_dir, f"{model_type}_{dataset}_test_predictions.npz")

            for fold in range(n_folds):
                print(f"  Dataset: {dataset} | Fold {fold + 1}/{n_folds}")
                fold_dir   = os.path.join(dataset_path, f"fold{fold}")
                train_path = os.path.join(fold_dir, "train.csv")
                val_path   = os.path.join(fold_dir, "val.csv")
                test_path  = os.path.join(fold_dir, "test.csv")

                behavior_train_arr, behavior_val_arr, behavior_test_arr = None, None, None
                if use_behavior:
                    behavior_train_arr = np.load(os.path.join(fold_dir, "behavior_train.npy"))
                    behavior_val_arr   = np.load(os.path.join(fold_dir, "behavior_val.npy"))
                    behavior_test_arr  = np.load(os.path.join(fold_dir, "behavior_test.npy"))

                loader_args = dict(q_matrices=q_matrices, kqn=(model_type == 'KQN'))
                trainLoader, valLoader = getDataLoader(
                    train_path, val_path, bs, questions, max_length,
                    behavior_train=behavior_train_arr, behavior_test=behavior_val_arr, **loader_args
                )
                _, testLoader = getDataLoader(
                    train_path, test_path, bs, questions, max_length,
                    behavior_train=behavior_train_arr, behavior_test=behavior_test_arr, **loader_args
                )

                for run in range(n_runs):
                    print(f"  Dataset: {dataset} | Fold {fold + 1}/{n_folds} | Run {run + 1}/{n_runs}")
                    setup_seed(seed + fold * n_runs + run)

                    input_dim = 16 + q_feature_dim + b_feature_dim if questions > 1000 else 2 * questions + q_feature_dim + b_feature_dim
                    model, compressed = create_model(
                        model_type, questions, input_dim, hidden, layers, heads, dropout, max_length, device
                    )
                    optimizer  = Adam(model.parameters(), lr=lr)
                    loss_func  = lossFunc(questions, max_length, device, compressed=compressed)
                    model_size = sum(p.numel() for p in model.parameters())

                    t_train = 0
                    history = {"epoch": [], "train": [], "val": []}
                    # Early stopping on the validation loss (held-out train fold, never the test set)
                    best_val_loss, best_epoch, best_state = float("inf"), 0, None
                    epochs_without_improvement = 0

                    for epoch in range(epochs):
                        t0 = time.time()
                        model, optimizer = train_epoch(model, trainLoader, optimizer,
                                                       loss_func, device, model_type)
                        t_train += time.time() - t0

                        if not (early_stopping or record_history):
                            continue

                        va = evaluate_epoch(model, valLoader, loss_func, device, model_type)
                        line = f"    epoch {epoch + 1:3d}/{epochs} | val loss {va['loss']:.4f} auc {va['auc']:.4f}"
                        if record_history:
                            tr = evaluate_epoch(model, trainLoader, loss_func, device, model_type)
                            history["epoch"].append(epoch + 1)
                            history["train"].append(tr)
                            history["val"].append(va)
                            line += f" | train loss {tr['loss']:.4f} auc {tr['auc']:.4f}"

                        if va["loss"] < best_val_loss - min_delta:
                            best_val_loss, best_epoch = va["loss"], epoch + 1
                            best_state = copy.deepcopy(model.state_dict())
                            epochs_without_improvement = 0
                            line += "  *"
                        else:
                            epochs_without_improvement += 1
                        print(line)

                        if early_stopping and epochs_without_improvement >= patience:
                            print(f"    early stopping at epoch {epoch + 1}: no improvement of the "
                                  f"val loss for {patience} epochs (best epoch {best_epoch})")
                            break

                    if early_stopping and best_state is not None:
                        model.load_state_dict(best_state)  # evaluate the weights of the best epoch
                    else:
                        best_epoch = epoch + 1  # no early stopping: last epoch

                    if record_history:
                        hist_dir = os.path.join(results_dir, config_name, "history")
                        os.makedirs(hist_dir, exist_ok=True)
                        with open(os.path.join(hist_dir, f"{model_type}_{dataset}_fold{fold}_run{run}.json"), "w") as f:
                            json.dump({"model": model_type, "dataset": dataset, "fold": fold, "run": run,
                                       "best_epoch": best_epoch, "early_stopping": early_stopping,
                                       **history}, f, indent=2)

                    model.eval()
                    print("    validation (held-out train fold):")
                    val_res = test_epoch(model, valLoader, loss_func, device, model_type)

                    print("    test (whole test set):")
                    t0 = time.time()
                    test_res, test_pred, test_true = test_epoch(model, testLoader, loss_func, device, model_type,
                                                                return_predictions=True)
                    t_infer = time.time() - t0

                    for k in SCALAR_METRICS:
                        metrics[k].append(test_res[k])
                        metrics["val_" + k].append(val_res[k])
                    # reliability diagram: bins summed over all folds x runs (pooled)
                    for split, res in (("test", test_res), ("val", val_res)):
                        b = res["calibration_bins"]
                        pool = pooled_bins.setdefault(split, {"n_bins": b["n_bins"], "count": np.zeros(b["n_bins"]),
                                                              "sum_pred": np.zeros(b["n_bins"]),
                                                              "sum_true": np.zeros(b["n_bins"])})
                        for key in ("count", "sum_pred", "sum_true"):
                            pool[key] += np.array(b[key])
                    metrics["best_epoch"].append(best_epoch)
                    metrics["training_time"].append(t_train)
                    metrics["inference_time"].append(t_infer)
                    metrics["model_size"].append(model_size)

                    if val_res["auc"] > best_saved["val_auc"]:
                        best_saved = {"fold": fold, "run": run, "epoch": best_epoch,
                                      **{"val_" + k: val_res[k] for k in SCALAR_METRICS},
                                      **{"test_" + k: test_res[k] for k in SCALAR_METRICS}}
                        os.makedirs(model_dir, exist_ok=True)
                        torch.save({
                            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            # everything needed to rebuild the model (see load_saved_model)
                            "model_args": {"model_type": model_type, "questions": questions,
                                           "input_dim": input_dim, "hidden": hidden, "layers": layers,
                                           "heads": heads, "dropout": dropout, "length": max_length},
                            "config": config_name, "q_matrix": q_matrix_arg, "behavior": use_behavior,
                            "dataset": dataset, "lr": lr, "batch_size": bs,
                            "seed": seed + fold * n_runs + run,
                            "selection": "best validation AUC over folds x runs",
                            **best_saved,
                        }, model_path)
                        # test predictions of the saved model: any other metric can be computed later
                        np.savez_compressed(pred_path, prediction=test_pred.astype(np.float32),
                                            label=test_true.astype(np.int8))
                        print(f"    -> new best model for {model_type}/{dataset} "
                              f"(val auc {val_res['auc']:.4f}), saved to {model_path}")

            summary = {
                "dataset":            dataset,
                "model":              model_type,
                "n_folds":            n_folds,
                "n_runs":             n_runs,
            }
            # test metrics: avg_<m>, std_<m> ; validation metrics: avg_val_<m>, std_val_<m>
            for prefix in ("", "val_"):
                for k in SCALAR_METRICS:
                    summary[f"avg_{prefix}{k}"] = float(np.mean(metrics[prefix + k]))
                    summary[f"std_{prefix}{k}"] = float(np.std(metrics[prefix + k]))
            summary.update({
                "max_epochs":         epochs,
                "patience":           patience,
                "best_epochs":        metrics["best_epoch"],
                "avg_best_epoch":     np.mean(metrics["best_epoch"]),
                "avg_training_time":  np.mean(metrics["training_time"]),
                "avg_inference_time": np.mean(metrics["inference_time"]),
                "model_size":         np.mean(metrics["model_size"]),
                # pooled over folds x runs, for the reliability diagram (plot_calibration.py)
                "calibration_bins":   {split: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                               for k, v in b.items()} for split, b in pooled_bins.items()},
                "saved_model":        {"path": model_path, "test_predictions": pred_path, **best_saved},
            })
            model_results.append(summary)

        os.makedirs(os.path.join(results_dir, config_name), exist_ok=True)
        with open(os.path.join(results_dir, config_name, f"{model_type}_summary.json"), "w") as f:
            json.dump(model_results, f, indent=4)
        print(f"  Results saved → {results_dir}/{config_name}/{model_type}_summary.json")

    if not (model_filter or dataset_filter):
        print("\nSaving comparison summary...")
        save_comparison_summary(config_name)
    print("Done.")


# Every configuration produced by n_runs.py: q-matrix choice x (with / without behavior features)
CONFIGS = [base + suffix
           for suffix in ('', '_behavior')
           for base in ('baseline', 'q_matrix_spy', 'q_matrix_piaf', 'q_matrix_both')]


def list_configs(results_root):
    """Known configurations first (fixed order), then any other results/<config>/ folder found."""
    found = sorted(d for d in os.listdir(results_root)
                   if os.path.isdir(os.path.join(results_root, d)) and d not in CONFIGS
                   and any(f.endswith('_summary.json') for f in os.listdir(os.path.join(results_root, d))))
    return CONFIGS + found


def load_all_results(results_root):
    """{"<model>:<dataset>": {config: record}} over all configurations."""
    configs = list_configs(results_root)
    summary = {}
    for cfg in configs:
        config_dir = os.path.join(results_root, cfg)
        if not os.path.isdir(config_dir):
            continue
        for filename in os.listdir(config_dir):
            if not filename.endswith('_summary.json'):
                continue
            model_name = filename.replace('_summary.json', '')
            with open(os.path.join(config_dir, filename), 'r') as f:
                records = json.load(f)
            for rec in records:
                key = f"{model_name}:{rec['dataset']}"
                summary.setdefault(key, {})[cfg] = rec
    return configs, summary


def save_comparison_summary(current_config):
    results_root = os.path.join(_BASE, 'results')
    _, full = load_all_results(results_root)
    summary = {key: {cfg: {k: rec[k] for k in ('avg_auc', 'std_auc', 'avg_accuracy', 'avg_f1',
                                               'avg_bce', 'avg_brier', 'avg_ece') if k in rec}
                     for cfg, rec in per_cfg.items()}
               for key, per_cfg in full.items()}

    output_path = os.path.join(results_root, 'comparison_summary.json')
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"Comparison summary saved → {output_path}")


def compare_results():
    results_root = os.path.join(_BASE, 'results')
    configs, summary = load_all_results(results_root)

    for key in sorted(summary):
        print(f"\n{key}")
        for cfg in configs:
            if cfg in summary[key]:
                rec = summary[key][cfg]
                line = (f"  {cfg:<24} auc={rec['avg_auc']:.3f} ± {rec.get('std_auc', 0):.3f}, "
                        f"acc={rec['avg_accuracy']:.3f}, f1={rec['avg_f1']:.3f}")
                if 'avg_ece' in rec:  # calibration metrics (runs made after they were added)
                    line += (f", bce={rec['avg_bce']:.3f}, brier={rec['avg_brier']:.3f}, "
                             f"ece={rec['avg_ece']:.3f} ± {rec['std_ece']:.3f}")
                print(line)
            else:
                print(f"  {cfg:<24} missing")

    output_path = os.path.join(results_root, 'comparison_summary.json')
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"\nComparison summary saved → {output_path}")


if __name__ == '__main__':
    main()
