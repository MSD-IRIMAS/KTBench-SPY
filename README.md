# Deep Knowledge Tracing on SPY, a computational thinking game

Code for the paper **"Label Definition Matters as Much as Architecture: A Study of Deep Knowledge
Tracing on a Computational Thinking Game"**.

We apply the seven deep knowledge tracing (DKT) models of [KTBench](#references) to the traces of
[SPY](#references), an open-source block programming game for computational thinking (3,837 learners, 59 missions, 81,785 attempts). We compare them with a learner-independent
item-difficulty baseline and vary four decisions together:

| Decision | Values |
|---|---|
| Architecture | RNN, LSTM, DKT+, DKVMN, SAKT, KQN, FCN |
| Definition of success (target) | `success`, `three_stars`, `first_attempt`, `expert` |
| Mission → competency mapping | none, SPY matrix (37 game mechanics), PIAF matrix (20 CT competencies), both |
| Behavioural variables | absent, present (6 variables per attempt) |

7 models × 4 targets × 8 input configurations × 5 folds × 5 seeds = **5,600 runs**.

### Main findings

- All seven models beat the item-difficulty baseline on every target. The best model gains between
  0.0165 and 0.0675 AUC over it.
- The definition of success changes this gain by a factor of four. The requirement (completion vs.
  three stars) matters more than the unit (every attempt vs. first attempt).
- Neither competency framework helps. Supplying no mapping gives the best AUC in 16 of the 28
  model × target pairs.
- The behavioural variables give a small but consistent gain (+0.0029 AUC on average, positive in
  26 of the 28 pairs).

---

## The four targets

The game grades an attempt on several levels, so the binary label is a choice. We cross two units of
analysis with two requirements (`prepare_data.py`, `prepare_targets`):

| Target | Unit | Requirement | Interactions | Positive |
|---|---|---|---:|---:|
| `success` | every attempt | completed | 81,785 | 71.3% |
| `three_stars` | every attempt | three stars | 81,785 | 51.3% |
| `first_attempt` | first attempt at each mission | completed | 49,305 | 81.0% |
| `expert` | first attempt at each mission | three stars | 49,305 | 60.8% |

## Repository layout

```
prepare_data.py          raw traces -> KTBench sequences, 4 targets, 5 folds, Q-matrices, behaviour arrays
n_runs.py                trains and evaluates the 7 models for one input configuration
run_all.sh               full pipeline on one machine (8 configurations + plots + comparison)
slurm/                   same pipeline on a SLURM cluster (1 GPU job per configuration)
models/                  RNN/LSTM, DKT+, DKVMN, SAKT, KQN, FCN
load_data/               sequence reader and PyTorch data loaders
evaluations/             loss with padding mask, training loop, metrics (AUC, BCE, Brier, ECE)
baselines/
  item_difficulty.py     item-difficulty baseline, scored through the same evaluation code as the models
analysis/
  paper_results.py       Table 2, the statistics of Section 5 and Figure 1, from the result summaries
plot_history.py          train/validation curves per epoch (needs --history)
plot_calibration.py      reliability diagrams and metric panels
```

## Installation

Python ≥ 3.8.

```sh
pip install -r requirements.txt
```

## Data

The SPY traces are **not included** in this repository. Place them in `data/`:

```
data/train.csv        attempts of the training period
data/test.csv         attempts of the test period (all after the training period)
data/ExportSPY.xlsx   missions x SPY competencies (game mechanics), first column "Missions"
data/ExportPIAF.xlsx  missions x PIAF competencies, first column "Missions"
```

`train.csv` and `test.csv` have one row per attempt with the columns
`ID, Class, scenario, level, Nb_etoile, Score, Success, First_Attempt, Bugged, Insertion,
Suppression, Execution, Modification, Renommage, duration, Timestamp`.
A mission is identified by its level file (`level`). The behavioural variables are `Insertion`,
`Suppression`, `Modification`, `Renommage` (program zones renamed), `Execution` and `duration`.

## Reproducing the experiments

### 1. Prepare the data

```sh
python3 prepare_data.py
```

This script:
- removes the three scenarios used to test the game (`testfromscenarioeditor`, `testfromurl`,
  `person wadea 1`) and the mission `els` (48 attempts and 10 learners, all in the test period);
- maps each level file to a question id (59 missions);
- builds the four targets, keeping only the first attempt at each mission for `first_attempt` and
  `expert`;
- splits the **training learners** into 5 folds (`KFold`, seed 42). The test period is never part of
  the cross-validation;
- writes, for each target and fold, `processed_data/<target>/fold<k>/{train,val,test}.csv` in the
  KTBench 3-line format (length / question ids / labels);
- writes the behaviour arrays `behavior_{train,val,test}.npy` (log1p, then z-score with the
  statistics of the fold's training learners only);
- writes the two Q-matrices `processed_data/q_matrix_{spy,piaf}.csv`.

### 2. Train and evaluate the models

On one machine, all 8 configurations:

```sh
bash run_all.sh
```

Or one configuration at a time:

```sh
python3 n_runs.py --hidden=128 --q_matrix=none              # reference configuration
python3 n_runs.py --hidden=128 --q_matrix=spy --behavior     # SPY matrix + behavioural variables
python3 n_runs.py --hidden=128 --model=KQN --dataset=expert  # one model, one target
python3 n_runs.py --hidden=128 --compare                     # compare all saved configurations
```

`--q_matrix` is one of `none`, `spy`, `piaf`, `both`. The output folder is `results/<config>/`, where
`<config>` is `baseline`, `q_matrix_spy`, `q_matrix_piaf` or `q_matrix_both`, with the suffix
`_behavior` when `--behavior` is given.

On a SLURM cluster, edit the `#SBATCH -A` account and `--mail-user` lines in `slurm/*.slurm`, then:

```sh
REPO=/path/to/this/repo CONDA_ENV=/path/to/env bash slurm/submit_all.sh
```

### 3. Baseline and paper numbers

```sh
python3 baselines/item_difficulty.py   # -> baselines/results/summary.json
python3 analysis/paper_results.py      # -> analysis/output/ + statistics printed
```

## Protocol

| Element | Value |
|---|---|
| Input at step t | one-hot of (mission, outcome), 2 × 59 dims, + optional Q-matrix row(s) of the mission, + optional 6 behavioural variables of attempt t |
| Prediction | outcome of attempt t+1. The behaviour of the attempt to predict is never supplied |
| Optimiser | Adam, learning rate 0.001, batch size 64 |
| Architecture | 1 hidden layer of 128 units, dropout 0.1 (SAKT: 8 heads; DKVMN: memory size 50) |
| DKT+ | regularisation λ_r = 0.10, λ_w1 = 0.003, λ_w2 = 3.0 (Yeung & Yeung, 2018), training loss only |
| Training | at most 50 epochs. Early stopping when the validation BCE has not improved by more than 1e-4 for 5 epochs. The weights of the best epoch are restored |
| Cross-validation | 5 folds over the training learners: train on 4 folds, stop on the 5th, evaluate on the **whole test period** |
| Seeds | 5 runs per fold → 25 runs per combination, reported as mean ± std |
| Sequences | not truncated (max length 232 for every attempt, 58 for first attempts), padded positions masked from the loss and the metrics |
| Metrics | AUC (main), ECE (10 equal-width bins), plus BCE, Brier, accuracy, F1 |
| Baseline | p(q) = (s_q + α p̄) / (n_q + α), α = 5, fitted on the fold's training learners |

### Outputs

```
results/<config>/<Model>_summary.json      mean/std of every metric (test and validation), calibration bins
results/<config>/models/<Model>_<target>.pt   best of the 25 runs (chosen on validation AUC)
results/<config>/models/<Model>_<target>_test_predictions.npz
results/<config>/history/                  per-epoch curves (with --history)
results/comparison_summary.json            all configurations side by side
```

A saved model can be reloaded with:

```python
from n_runs import load_saved_model
model, info = load_saved_model("results/baseline/models/KQN_expert.pt")
```

## References

- KTBench: A. El Ayady, M. Devanne, G. Forestier, N. El Mawas. *KTBench: A unified evaluation
  framework for deep knowledge tracing*. CSEDU 2026.
- SPY: M. Muratet. *SPY : un jeu sérieux partagé pour étudier l'apprentissage de la pensée
  informatique*. Atelier APIMU, EIAH 2023.
- PIAF: Y. Parmentier et al. *PIAF: developing computational and algorithmic thinking in
  fundamental education*. EdMedia 2020.
