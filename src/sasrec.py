"""SASRec (Kang & McAuley, 2018) in plain PyTorch.

A small causal Transformer reads a customer's purchases in date order and, at
each position, predicts the next item. Items are plain IDs, so an item that is
not in train has no embedding and can never be recommended (cold score = 0).

Difference from the paper: the loss is full softmax cross-entropy over all items
instead of binary cross-entropy with one sampled negative.
"""
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def build_vocab(train: pd.DataFrame) -> dict[str, int]:
    """article_id -> 1..N. Index 0 is reserved for padding."""
    return {item: i for i, item in enumerate(sorted(train["article_id"].unique()), start=1)}


def build_sequences(train: pd.DataFrame, vocab: dict[str, int]) -> dict[str, list[int]]:
    """customer_id -> item indices, oldest first (same-day order = file order)."""
    ordered = train.sort_values("t_dat", kind="stable")
    ids = ordered["article_id"].map(vocab)
    return ids.groupby(ordered["customer_id"], sort=True).agg(list).to_dict()


def pad_batch(seqs: list[list[int]], max_len: int) -> torch.Tensor:
    """Keep the last `max_len` items of each sequence, left-padded with 0."""
    out = torch.zeros(len(seqs), max_len, dtype=torch.long)
    for row, seq in enumerate(seqs):
        tail = seq[-max_len:]
        out[row, max_len - len(tail):] = torch.tensor(tail, dtype=torch.long)
    return out


class SASRec(nn.Module):
    def __init__(self, n_items: int, max_len: int = 50, dim: int = 64,
                 n_layers: int = 2, n_heads: int = 2, dropout: float = 0.2):
        super().__init__()
        self.max_len, self.n_heads = max_len, n_heads
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, dim)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        layer = nn.TransformerEncoderLayer(
            dim, n_heads, dim_feedforward=4 * dim, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq (batch, len) -> hidden states (batch, len, dim)."""
        length = seq.shape[1]
        pos = torch.arange(length, device=seq.device)
        x = self.drop(self.item_emb(seq) + self.pos_emb(pos))
        # True = may NOT attend: block the future and padding positions.
        future = torch.ones(length, length, dtype=torch.bool, device=seq.device).triu(1)
        blocked = future | (seq == 0)[:, None, :]
        # every position may attend to itself, so no row is fully blocked (avoids NaN)
        blocked &= ~torch.eye(length, dtype=torch.bool, device=seq.device)
        blocked = blocked.repeat_interleave(self.n_heads, dim=0)
        return self.norm(self.encoder(x, mask=blocked))

    def scores(self, hidden: torch.Tensor) -> torch.Tensor:
        """Dot product with every item embedding (column 0 = padding)."""
        return hidden @ self.item_emb.weight.T


def train_epoch(model, seqs, optimizer, scaler, batch_size, device, generator) -> float:
    """One pass over all sequences of length >= 2. Returns the mean loss."""
    model.train()
    usable = [s for s in seqs if len(s) >= 2]
    data = pad_batch(usable, model.max_len + 1)
    order = torch.randperm(len(data), generator=generator)
    total, count = 0.0, 0
    for start in range(0, len(order), batch_size):
        batch = data[order[start:start + batch_size]].to(device)
        inputs, targets = batch[:, :-1], batch[:, 1:]
        keep = (inputs != 0) & (targets != 0)
        with torch.autocast(device, enabled=device == "cuda"):
            hidden = model(inputs)[keep]
            loss = F.cross_entropy(model.scores(hidden), targets[keep])
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * int(keep.sum())
        count += int(keep.sum())
    return total / count


@torch.no_grad()
def recommend(model, sequences, vocab, customers, k=12, fallback=None,
              device="cuda", batch_size=256) -> dict[str, list[str]]:
    """Top-k items per customer; customers with no history get `fallback`.
    Already-bought items are allowed (re-buying is common in fashion)."""
    model.eval().to(device)
    items = {i: item for item, i in vocab.items()}
    out = {c: list(fallback or []) for c in customers}
    known = [c for c in customers if c in sequences]
    for start in range(0, len(known), batch_size):
        batch = known[start:start + batch_size]
        seq = pad_batch([sequences[c] for c in batch], model.max_len).to(device)
        scores = model.scores(model(seq)[:, -1])
        scores[:, 0] = float("-inf")  # never recommend padding
        top = scores.topk(min(k, len(vocab)), dim=1).indices.tolist()
        for c, row in zip(batch, top):
            out[c] = [items[i] for i in row]
    return out
