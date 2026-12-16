import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, h, d_model, dropout):
        super(Encoder, self).__init__()
        self.multi_headed_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=h, dropout=dropout, batch_first=True)
        self.feed_forward = PositionwiseFeedForward(d_model, d_model * 4, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, query, interactions, mask):
        # query = next exercise, key/value = past interactions (Pandey & Karypis, 2019)
        attn_output, _ = self.multi_headed_attention(query, interactions, interactions, attn_mask=mask)
        x = self.norm1(query + self.dropout1(attn_output))
        return self.norm2(x + self.dropout2(self.feed_forward(x)))

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.w_2(self.dropout(self.relu(self.w_1(x))))

class Embedding(nn.Module):
    def __init__(self, n_questions, length, embedding_dim, input_dim=None):
        super().__init__()
        self.n_questions = n_questions
        self.input_dim = input_dim if input_dim is not None else n_questions * 2
        self.x_emb = nn.Linear(n_questions, embedding_dim, bias=False)
        self.y_emb = nn.Linear(self.input_dim, embedding_dim, bias=False)
        self.pos_emb = nn.Embedding(length, embedding_dim)

    def forward(self, y):  # shape: [batch_size, length, input_dim]
        n_batch, length = y.shape[0], y.shape[1]
        x = y[:, :, 0:self.n_questions] + y[:, :, self.n_questions:2 * self.n_questions]
        # query at step t is the exercise of step t+1 (zeros after the last step)
        x_next = torch.zeros_like(x)
        x_next[:, :-1] = x[:, 1:]
        p = torch.arange(length, device=y.device).repeat(n_batch, 1)
        pos = self.pos_emb(p)
        y = self.y_emb(y) + pos  # [batch_size, length, embedding_dim]
        x = self.x_emb(x_next)   # [batch_size, length, embedding_dim]
        return (x, y)

class SAKTModel(nn.Module):
    def __init__(self, h, length, d_model, n_question, dropout, input_dim=None):
        super(SAKTModel, self).__init__()
        self.n_question = n_question
        self.embedding = Embedding(n_question, length, d_model, input_dim=input_dim)
        self.encoder = Encoder(h, d_model, dropout)
        self.w = nn.Linear(d_model, 1)
        self.sig = nn.Sigmoid()

    def forward(self, y):  # shape of input: [batch_size, length, questions * 2]
        x, y = self.embedding(y)  # shape: [batch_size, length, d_model]
        length = y.shape[1]
        # step t (query = exercise t+1) may only attend to interactions 0..t
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=y.device), diagonal=1)
        encode = self.encoder(x, y, mask)  # shape: [batch_size, length, d_model]
        res = self.sig(self.w(encode))     # shape: [batch_size, length, 1]
        # the query already encodes the next question; broadcast so that the
        # loss (pred[t] . delta[t+1]) recovers this probability
        return res.expand(-1, -1, self.n_question)
