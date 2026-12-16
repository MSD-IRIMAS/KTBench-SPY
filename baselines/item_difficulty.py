import json
import os
import sys

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ('load_data', 'evaluations', 'models', ''):
    sys.path.insert(0, os.path.join(_BASE, sub))

import numpy as np
import torch
import torch.nn as nn
from docopt import docopt

from dataloader import getDataLoader
from readdata import DataReader
from evaluation import lossFunc, test_epoch
from n_runs import load_question_ids

DATASETS = ['first_attempt', 'expert', 'success', 'three_stars']
METRICS = ['auc', 'bce', 'brier', 'ece', 'accuracy', 'f1', 'mean_pred', 'pos_rate', 'n_predictions']
BATCH_SIZE = 64  # n_runs.py default --bs; has no effect on the scored pairs (test loader is not shuffled)


class ItemDifficultyModule(nn.Module):
    """Output [batch, length, n_questions]: p(q) at every step, independent of the input."""

    def __init__(self, p):
        super().__init__()
        self.register_buffer('p', torch.as_tensor(p, dtype=torch.float32))

    def forward(self, x):
        return self.p.view(1, 1, -1).expand(x.shape[0], x.shape[1], -1)


def read_sequences(path):
    """[(questions, answers)] per learner, 3-line format written by prepare_data.py."""
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    seqs = []
    for i in range(0, len(lines), 3):
        n = int(lines[i].strip(','))
        q = [int(x) for x in lines[i + 1].strip(',').split(',') if x][:n]
        a = [int(x) for x in lines[i + 2].strip(',').split(',') if x][:n]
        seqs.append((q, a))
    return seqs


def fit(train_path, n_questions, alpha):
    seqs = read_sequences(train_path)
    q = np.array([x for qs, _ in seqs for x in qs], dtype=int)
    a = np.array([x for _, as_ in seqs for x in as_], dtype=float)
    p_global = a.mean()
    attempts = np.bincount(q, minlength=n_questions).astype(float)
    successes = np.bincount(q, weights=a, minlength=n_questions)
    return (successes + alpha * p_global) / (attempts + alpha), p_global, int((attempts == 0).sum())


def pairs_reference(path, p):
    """Direct computation, independent of the loader: p(q_{t+1}) and y_{t+1} for t = 0..n-2."""
    seqs = read_sequences(path)
    pred = np.array([p[x] for qs, _ in seqs for x in qs[1:]])
    lab = np.array([x for _, as_ in seqs for x in as_[1:]], dtype=float)
    return pred, lab


def kt_models_pairs(dataset):
    """Pairs scored on the test set by each KT model of results/baseline (read-only)."""
    out = {}
    d = os.path.join(_BASE, 'results', 'baseline')
    if not os.path.isdir(d):
        return out
    for fname in sorted(os.listdir(d)):
        if not fname.endswith('_summary.json'):
            continue
        with open(os.path.join(d, fname)) as f:
            for rec in json.load(f):
                if rec['dataset'] == dataset and 'calibration_bins' in rec:
                    total = sum(rec['calibration_bins']['test']['count'])
                    out[rec['model']] = total / (rec['n_folds'] * rec['n_runs'])
    return out


def run_dataset(dataset, alphas, device):
    dpath = os.path.join(_BASE, 'processed_data', dataset)
    fold_dirs = sorted(d for d in os.listdir(dpath)
                       if d.startswith('fold') and os.path.isdir(os.path.join(dpath, d)))
    # same definitions as n_runs.py main()
    q_ids = (load_question_ids(os.path.join(dpath, 'fold0', 'train.csv')) +
             load_question_ids(os.path.join(dpath, 'fold0', 'val.csv')) +
             load_question_ids(os.path.join(dpath, 'fold0', 'test.csv')))
    questions = max(max(seq) for seq in q_ids) + 1
    max_length = max(len(seq) for seq in q_ids)
    loss_func = lossFunc(questions, max_length, device, compressed=questions > 1000)
    print(f"{dataset}: questions={questions} max_length={max_length}")

    res = {al: {'test': {m: [] for m in METRICS}, 'val': {m: [] for m in METRICS}, 'unseen_missions': []}
           for al in alphas}
    checks = {}
    for fold in fold_dirs:
        fd = os.path.join(dpath, fold)
        train_path, val_path, test_path = (os.path.join(fd, f'{s}.csv') for s in ('train', 'val', 'test'))
        # exactly the two calls of n_runs.py (q_matrices=[] : configuration "baseline")
        _, valLoader = getDataLoader(train_path, val_path, BATCH_SIZE, questions, max_length,
                                     q_matrices=[], kqn=False)
        _, testLoader = getDataLoader(train_path, test_path, BATCH_SIZE, questions, max_length,
                                      q_matrices=[], kqn=False)

        for al in alphas:
            p, p_global, n_unseen = fit(train_path, questions, al)
            model = ItemDifficultyModule(p)
            for split, loader, path in (('val', valLoader, val_path), ('test', testLoader, test_path)):
                r, pred, lab = test_epoch(model, loader, loss_func, device, 'RNN', return_predictions=True)
                ref_pred, ref_lab = pairs_reference(path, p)
                assert len(pred) == len(ref_pred), (dataset, fold, split, len(pred), len(ref_pred))
                assert np.allclose(pred, ref_pred, atol=1e-6) and np.array_equal(lab, ref_lab), \
                    f"{dataset}/{fold}/{split}: loader pairs differ from the direct computation"
                for m in METRICS:
                    res[al][split][m].append(r[m])
            res[al]['unseen_missions'].append(n_unseen)

        n_test = res[alphas[0]]['test']['n_predictions'][-1]
        if 'kqn_mask' not in checks:
            kqn = DataReader(train_path, test_path, max_length, questions).getTestData(kqn=True)
            checks['kqn_mask'] = int(kqn['mask'].sum())
        checks.setdefault('test_pairs_per_fold', []).append(n_test)

    n_test = checks['test_pairs_per_fold'][0]
    assert all(n == n_test for n in checks['test_pairs_per_fold'])
    assert checks['kqn_mask'] == n_test, f"KQN mask {checks['kqn_mask']} != {n_test}"
    kt = kt_models_pairs(dataset)
    for model_name, n in kt.items():
        assert n == n_test, f"{model_name} scored {n} test pairs, baseline {n_test}"
    checks['kt_models_test_pairs'] = kt

    summary = {'dataset': dataset, 'questions': questions, 'max_length': max_length,
               'n_folds': len(fold_dirs), 'n_runs': 1, 'test_pairs': n_test,
               'val_pairs_per_fold': res[alphas[0]]['val']['n_predictions'], 'checks': checks, 'alphas': {}}
    for al in alphas:
        s = {'unseen_missions_per_fold': res[al]['unseen_missions']}
        for split in ('test', 'val'):
            pre = '' if split == 'test' else 'val_'
            for m in METRICS:
                if m == 'n_predictions':
                    continue
                v = res[al][split][m]
                s[f'avg_{pre}{m}'] = float(np.mean(v))
                s[f'std_{pre}{m}'] = float(np.std(v))
                s[f'{pre}{m}_per_fold'] = v
        summary['alphas'][str(al)] = s
    return summary


def write_markdown(path, summaries):
    lines = ["# Item-difficulty baseline, same evaluation path as n_runs.py", "",
             "Test set (whole temporal test set), mean ± std over the 5 folds (np.std, ddof=0).", ""]
    for s in summaries:
        lines += [f"## {s['dataset']} — {s['test_pairs']} test pairs (checked identical to the KT models)", "",
                  "| alpha | AUC | BCE | Brier | ECE |", "|---|---|---|---|---|"]
        for al, r in s['alphas'].items():
            cells = [f"{r[f'avg_{m}']:.4f} ± {r[f'std_{m}']:.4f}" for m in ('auc', 'bce', 'brier', 'ece')]
            lines.append(f"| {al} | " + " | ".join(cells) + " |")
        lines.append("")
    with open(path, 'w') as f:
        f.write("\n".join(lines))


def main():
    args = docopt(__doc__)
    alphas = [float(x) for x in args['--alphas'].split(',')]
    alphas = [int(a) if a.is_integer() else a for a in alphas]
    out = os.path.realpath(os.path.join(_BASE, args['--out']))
    for forbidden in ('results', 'processed_data'):
        root = os.path.realpath(os.path.join(_BASE, forbidden))
        if out == root or out.startswith(root + os.sep):
            raise ValueError(f"--out must not be inside {forbidden}/")
    device = torch.device('cpu')

    summaries = [run_dataset(ds, alphas, device) for ds in DATASETS]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summaries, f, indent=2)
    write_markdown(os.path.join(out, 'summary.md'), summaries)
    print(f"\nWritten to {out}/summary.json and summary.md")


if __name__ == '__main__':
    main()
