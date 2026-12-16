import torch
import torch.nn as nn
import torch.nn.functional as F


class DKTPlusModel(nn.Module):
    """
    DKT+ (Yeung & Yeung, 2018): a DKT whose training loss adds
        lambda_r  * r   (reconstruction: prediction at t for q_t vs a_t)
        lambda_w1 * w1  (L1 waviness between successive prediction vectors)
        lambda_w2 * w2  (squared L2 waviness)
    Defaults = values of the original paper.

    The main next-step BCE is the shared lossFunc (evaluation.py); train_epoch adds
    regularization() on top of it for model_type == 'DKTPlus'. Evaluation metrics are
    computed exactly as for the other models (no regularization at test time).
    """

    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, device,
                 lambda_r=0.10, lambda_w1=0.003, lambda_w2=3.0):
        super(DKTPlusModel, self).__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, layer_dim, batch_first=True, nonlinearity='tanh')
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.device = device
        self.num_questions = output_dim

        self.lambda_r = lambda_r
        self.lambda_w1 = lambda_w1
        self.lambda_w2 = lambda_w2

    def forward(self, x):
        h0 = torch.zeros(self.rnn.num_layers, x.size(0), self.rnn.hidden_size, device=self.device)
        out, _ = self.rnn(x, h0)  # [batch, seq_len, hidden_dim]
        preds = self.sigmoid(self.fc(out))  # [batch, seq_len, num_questions]
        return preds

    def regularization(self, preds, data):
        """
        lambda_r * r + lambda_w1 * w1 + lambda_w2 * w2 for a one-hot batch.

        preds: [B, T, Q] model output; data: [B, T, 2Q + extra] one-hot inputs
        (columns [0, Q) = question answered correctly, [Q, 2Q) = answered incorrectly).
        Padding is excluded with a mask built from the inputs (same rule as lossFunc):
        position t is real iff its one-hot question vector is non-zero.

        Aggregation matches lossFunc (sum over students of a per-student mean), so the
        lambdas weigh the terms against the main loss as in the paper:
          r_i  = mean_t BCE(y_t . delta(q_t), a_t)                     over real t
          w1_i = sum_t ||y_t - y_{t-1}||_1   / (Q * (T_i - 1))         over real (t-1, t)
          w2_i = sum_t ||y_t - y_{t-1}||_2^2 / (Q * (T_i - 1))
        """
        Q = self.num_questions
        correct = data[:, :, :Q]
        delta = correct + data[:, :, Q:2 * Q]               # [B, T, Q] one-hot of q_t
        real = delta.sum(-1) > 0                             # [B, T]
        a = correct.sum(-1)                                  # [B, T] 1 if correct

        total = preds.new_zeros(())

        if self.lambda_r > 0.0:
            p_cur = (preds * delta).sum(-1).clamp(1e-7, 1 - 1e-7)   # y_t[q_t]
            bce = F.binary_cross_entropy(p_cur, a, reduction='none') * real
            n_real = real.sum(1)
            has = n_real > 0
            r = (bce.sum(1)[has] / n_real[has]).sum()
            total = total + self.lambda_r * r

        if self.lambda_w1 > 0.0 or self.lambda_w2 > 0.0:
            pair = (real[:, 1:] & real[:, :-1]).unsqueeze(-1)       # [B, T-1, 1]
            diff = (preds[:, 1:, :] - preds[:, :-1, :]) * pair
            n_pairs = pair.squeeze(-1).sum(1)
            has = n_pairs > 0
            denom = Q * n_pairs[has]
            if self.lambda_w1 > 0.0:
                w1 = (diff.abs().sum((1, 2))[has] / denom).sum()
                total = total + self.lambda_w1 * w1
            if self.lambda_w2 > 0.0:
                w2 = ((diff ** 2).sum((1, 2))[has] / denom).sum()
                total = total + self.lambda_w2 * w2

        return total
