import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
import numpy as np
from sklearn import metrics

# ------------------------------------------------------------
# Performance function
# ------------------------------------------------------------
N_CALIBRATION_BINS = 10  # equal-width bins on [0, 1] for ECE and the reliability diagram


def calibration_bins(gt_np, pred_np, n_bins=N_CALIBRATION_BINS):
    """
    Reliability diagram data: for each equal-width bin of predicted probability,
    count, sum of predictions and sum of observed outcomes.
    Sums (not means) so that bins of several runs can be added up later.
    """
    idx = np.clip((pred_np * n_bins).astype(int), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    sum_pred = np.bincount(idx, weights=pred_np, minlength=n_bins)
    sum_true = np.bincount(idx, weights=gt_np, minlength=n_bins)
    return {"n_bins": n_bins, "count": count.tolist(),
            "sum_pred": sum_pred.tolist(), "sum_true": sum_true.tolist()}


def expected_calibration_error(bins):
    """ECE = sum over bins of (n_bin / n) * |mean prediction - observed rate|."""
    count = np.array(bins["count"], dtype=float)
    nonempty = count > 0
    gap = np.abs(np.array(bins["sum_pred"])[nonempty] - np.array(bins["sum_true"])[nonempty]) / count[nonempty]
    return float((count[nonempty] / count.sum() * gap).sum())


def performance(ground_truth, prediction, verbose=True):
    """
    Discrimination: AUC (+ accuracy, F1 at threshold 0.5).
    Probability quality: BCE (log loss) and Brier score.
    Calibration only: ECE (10 equal-width bins) and calibration-in-the-large (mean prediction vs positive rate).
    """
    gt_np = ground_truth.detach().cpu().numpy().astype(float)
    pred_np = prediction.detach().cpu().numpy().astype(float)
    pred_binary = (pred_np >= 0.5).astype(int)
    pred_clipped = np.clip(pred_np, 1e-7, 1 - 1e-7)

    bins = calibration_bins(gt_np, pred_np)
    res = {
        "auc": float(metrics.roc_auc_score(gt_np, pred_np)),
        "accuracy": float(metrics.accuracy_score(gt_np, pred_binary)),
        "f1": float(metrics.f1_score(gt_np, pred_binary)),
        "precision": float(metrics.precision_score(gt_np, pred_binary, zero_division=0)),
        "bce": float(metrics.log_loss(gt_np, pred_clipped, labels=[0, 1])),
        "brier": float(np.mean((pred_np - gt_np) ** 2)),
        "ece": expected_calibration_error(bins),
        "mean_pred": float(pred_np.mean()),
        "pos_rate": float(gt_np.mean()),
        "n_predictions": int(len(gt_np)),
        "calibration_bins": bins,
    }
    if verbose:
        print(f"auc: {res['auc']:.4f} | acc: {res['accuracy']:.4f} | f1: {res['f1']:.4f} | "
              f"bce: {res['bce']:.4f} | brier: {res['brier']:.4f} | ece: {res['ece']:.4f} | "
              f"mean pred {res['mean_pred']:.3f} vs pos rate {res['pos_rate']:.3f} | "
              f"n_predictions: {res['n_predictions']}")
    return res

# ------------------------------------------------------------
# Loss function
# ------------------------------------------------------------
class lossFunc(nn.Module):
    def __init__(self, num_of_questions, max_step, device, compressed=True):
        super(lossFunc, self).__init__()
        self.crossEntropy = nn.BCELoss()
        self.num_of_questions = num_of_questions
        self.max_step = max_step
        self.device = device
        self.compressed = compressed

    def forward(self, pred, batch, true_labels=None):
        loss = 0
        prediction = torch.tensor([], device=self.device)
        ground_truth = torch.tensor([], device=self.device)

        for student in range(pred.shape[0]):
            if not self.compressed:
                data = batch[student][:, :2 * self.num_of_questions]
                delta = data[:, 0:self.num_of_questions] + data[:, self.num_of_questions:2 * self.num_of_questions]
                temp = pred[student][:self.max_step - 1].mm(delta[1:].t())
                index = torch.arange(self.max_step - 1, device=self.device).unsqueeze(0)
                p = temp.gather(0, index)[0]
                a = (((data[:, 0:self.num_of_questions] -
                       data[:, self.num_of_questions:2 * self.num_of_questions]).sum(1) + 1) // 2)[1:]
                # Keep only the real (t, t+1) pairs: question t+1 exists.
                # Mask built from the inputs, not from the prediction values: the former
                # "last p > 0" trimming kept the whole padding of 1-interaction students.
                real = delta[1:].sum(1) > 0
                p = p[real]
                a = a[real]
            else:
                p = pred[student][:self.max_step - 1][:, 0]
                a = true_labels[student]
                for i in reversed(range(len(p))):
                    if p[i] > 0:
                        p = p[:i + 1]
                        a = a[:i + 1]
                        break

            if len(p) == 0:
                continue

            loss += self.crossEntropy(p.float(), a.float())
            prediction = torch.cat([prediction, p])
            ground_truth = torch.cat([ground_truth, a])

        return loss, prediction, ground_truth

# ------------------------------------------------------------
# One ephoc train
# ------------------------------------------------------------
def train_epoch(model, trainLoader, optimizer, loss_func, device, model_type='RNN'):
    model.to(device).train()

    for batch in tqdm.tqdm(trainLoader, desc='Training:    ', mininterval=2):
        optimizer.zero_grad()

        if model_type == 'KQN':
            in_data, seq_len, next_skills, correctness, mask = [x.to(device) for x in batch]
            pred = model(in_data, seq_len, next_skills)
            loss = model.loss(pred, correctness, mask)

        elif model_type == 'LITE':
            batch = batch.to(device)
            pred = model(batch)
            loss, _, _ = loss_func(pred, batch)

        else:
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                data, labels = [x.to(device) for x in batch]
                pred = model(data)
                if getattr(loss_func, "compressed", False):
                    loss, _, _ = loss_func(pred, labels, true_labels=labels)
                else:
                    loss, _, _ = loss_func(pred, labels)
            else:
                data = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
                pred = model(data)
                loss, _, _ = loss_func(pred, data)
                if model_type == 'DKTPlus':
                    # DKT+ regularization (reconstruction + waviness), training only
                    loss = loss + model.regularization(pred, data)

        loss.backward()
        optimizer.step()

    return model, optimizer

# ------------------------------------------------------------
# Model evaluation
# ------------------------------------------------------------
def test_epoch(model, testLoader, loss_func, device, model_type='RNN', return_predictions=False):
    """
    Returns the metrics dict of performance(); with return_predictions=True,
    also (predictions, labels) as numpy arrays (real (t, t+1) pairs only, loader order).
    """
    prediction, ground_truth = predict_epoch(model, testLoader, loss_func, device, model_type)
    res = performance(ground_truth, prediction)
    if return_predictions:
        return res, prediction.detach().cpu().numpy(), ground_truth.detach().cpu().numpy()
    return res


def evaluate_epoch(model, loader, loss_func, device, model_type='RNN'):
    """
    Silent evaluation used for the training history (train / validation curves).
    loss = mean BCE over the real (t, t+1) pairs, computed the same way for every model.
    """
    prediction, ground_truth = predict_epoch(model, loader, loss_func, device, model_type, progress=False)
    res = performance(ground_truth, prediction, verbose=False)
    return {"loss": res["bce"], "auc": res["auc"], "acc": res["accuracy"], "f1": res["f1"],
            "brier": res["brier"], "ece": res["ece"]}


def predict_epoch(model, testLoader, loss_func, device, model_type='RNN', progress=True):
    """Predictions and labels on the real (t, t+1) pairs of a loader (padding excluded)."""
    model.to(device).eval()
    ground_truth = torch.tensor([], device=device)
    prediction = torch.tensor([], device=device)

    for batch in tqdm.tqdm(testLoader, desc='Testing:     ', mininterval=2, disable=not progress):
        with torch.no_grad():
            if model_type == 'KQN':
                in_data, seq_len, next_skills, correctness, mask = [x.to(device) for x in batch]
                pred = torch.sigmoid(model(in_data, seq_len, next_skills))

                if pred.dim() == 3:
                    pred = pred.squeeze(-1)

                # align mask and correctness to pred's actual sequence length
                t = pred.shape[1]
                if mask.shape[1] > t:
                    mask = mask[:, :t]
                elif mask.shape[1] < t:
                    mask = F.pad(mask, (0, t - mask.shape[1]), value=False)

                if correctness.shape[1] > t:
                    correctness = correctness[:, :t]
                elif correctness.shape[1] < t:
                    correctness = F.pad(correctness, (0, t - correctness.shape[1]), value=0)

                preds = pred.masked_select(mask)
                labels = correctness.masked_select(mask)

            elif model_type == 'LITE':
                batch = batch.to(device)
                pred = model(batch)
                _, preds, labels = loss_func(pred, batch)

            else:
                if isinstance(batch, (list, tuple)) and len(batch) == 2:
                    data, labels = [x.to(device) for x in batch]
                    pred = model(data)
                    if getattr(loss_func, "compressed", False):
                        _, preds, labels = loss_func(pred, labels, true_labels=labels)
                    else:
                        _, preds, labels = loss_func(pred, labels)
                else:
                    data = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
                    pred = model(data)
                    _, preds, labels = loss_func(pred, data)

        prediction = torch.cat([prediction, preds])
        ground_truth = torch.cat([ground_truth, labels])

    return prediction, ground_truth
