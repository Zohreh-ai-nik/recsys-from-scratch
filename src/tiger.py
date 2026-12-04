"""A small TIGER (Rajput et al., 2023, arXiv:2305.05065) built on Hugging Face T5.

Input: one hashed user token, then the 4 code tokens of each of the last 20 items.
Output: the 4 code tokens of the next item, decoded with beam search restricted to
codes that belong to a real candidate item.

Sizes follow the paper (d=128, FFN 1024, 6 heads of 64, dropout 0.1, ReLU,
2,000 user tokens, history 20); the number of layers is a parameter.
"""
import zlib

import numpy as np
import pandas as pd
import torch
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from split import time_split

LEVELS, CODEBOOK = 4, 256
N_USER_TOKENS = 2000
FIRST_USER_TOKEN = 1 + LEVELS * CODEBOOK
VOCAB = FIRST_USER_TOKEN + N_USER_TOKENS  # 0 = padding / decoder start


def item_tokens(codes: np.ndarray) -> np.ndarray:
    """codes[n, 4] in 0..255 -> token ids; each digit position has its own range."""
    assert codes.min() >= 0 and codes.max() < CODEBOOK
    return 1 + codes + CODEBOOK * np.arange(LEVELS)


def user_token(customer_id: str) -> int:
    return FIRST_USER_TOKEN + zlib.crc32(customer_id.encode()) % N_USER_TOKENS


def launch_items(tx: pd.DataFrame, test_days: int) -> set[str]:
    """Articles first sold (to anyone) inside the last `test_days` days of `tx`."""
    before, window = time_split(tx, test_days)
    return set(window["article_id"]) - set(before["article_id"])


def build_examples(seqs: list[list[int]]):
    """Flatten sequences; every item with a predecessor is one training target.
    Returns (flat items, start of each target's sequence, target positions)."""
    lengths = np.array([len(s) for s in seqs])
    flat = np.concatenate([np.asarray(s, dtype=np.int64) for s in seqs])
    starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
    targets = np.flatnonzero(np.arange(len(flat)) > starts)
    return flat, starts[targets], targets


def history_tokens(flat, starts, ends, users, tokens, max_items):
    """Encoder input for histories flat[start:end] (last `max_items`), left-padded."""
    index = ends[:, None] - np.arange(max_items, 0, -1)[None, :]
    valid = index >= starts[:, None]
    body = tokens[flat[np.where(valid, index, 0)]] * valid[:, :, None]
    return np.concatenate([users[:, None], body.reshape(len(ends), -1)], axis=1)


def encode_batch(histories, users, tokens, max_items=20) -> np.ndarray:
    lengths = np.array([len(h) for h in histories])
    ends = np.cumsum(lengths)
    flat = np.concatenate([np.asarray(h, dtype=np.int64) for h in histories])
    return history_tokens(flat, ends - lengths, ends, np.asarray(users), tokens, max_items)


def make_model(layers: int = 4) -> T5ForConditionalGeneration:
    return T5ForConditionalGeneration(T5Config(
        vocab_size=VOCAB, d_model=128, d_ff=1024, num_heads=6, d_kv=64,
        num_layers=layers, num_decoder_layers=layers, dropout_rate=0.1,
        feed_forward_proj="relu", decoder_start_token_id=0, pad_token_id=0,
        use_cache=False,
    ))


class TokenTrie:
    """Which next tokens lead to a real candidate item, for every code prefix."""

    def __init__(self, tokens: np.ndarray, device: str = "cpu"):
        """tokens[n_candidates, 4], every row unique."""
        t = torch.as_tensor(tokens, device=device)
        self.device, self.tables = device, []
        key = torch.zeros(len(t), dtype=torch.long, device=device)
        for level in range(LEVELS):
            prefixes, row = torch.unique(key, return_inverse=True)  # sorted
            allowed = torch.zeros(len(prefixes), VOCAB, dtype=torch.bool, device=device)
            allowed[row, t[:, level]] = True
            self.tables.append((prefixes, allowed))
            key = key * VOCAB + t[:, level]
        order = key.argsort()
        self.keys, self.items = key[order], order  # full code -> candidate row

    @torch.no_grad()
    def search(self, model, history, beams=50, k=12, family_k=12):
        """Returns (items[batch, k], family_items[batch, family_k]): candidate rows,
        best first; family_items holds one member of each top 3-digit prefix.
        Rows are -1 where fewer exist."""
        batch = len(history)
        mask = history != 0
        memory = model.encoder(input_ids=history, attention_mask=mask).last_hidden_state
        prefix = torch.zeros(batch, 1, 1, dtype=torch.long, device=self.device)  # decoder start
        key = torch.zeros(batch, 1, dtype=torch.long, device=self.device)
        score = torch.zeros(batch, 1, device=self.device)
        for level, (prefixes, allowed) in enumerate(self.tables):
            width = score.shape[1]
            rows = torch.arange(batch, device=self.device).repeat_interleave(width)
            logits = model(encoder_outputs=BaseModelOutput(last_hidden_state=memory[rows]),
                           attention_mask=mask[rows],
                           decoder_input_ids=prefix.reshape(batch * width, -1)).logits[:, -1]
            logp = logits.float().log_softmax(-1).reshape(batch, width, VOCAB)
            slot = torch.searchsorted(prefixes, key).clamp(max=len(prefixes) - 1)
            total = (score[:, :, None] + logp).masked_fill(~allowed[slot], -torch.inf)
            score, best = total.reshape(batch, -1).topk(min(beams, width * VOCAB), dim=1)
            parent, token = best // VOCAB, best % VOCAB
            prefix = torch.cat([prefix.gather(1, parent[:, :, None].expand(-1, -1, prefix.shape[2])),
                                token[:, :, None]], dim=2)
            key = key.gather(1, parent) * VOCAB + token
            if level == LEVELS - 2:  # 3 digits chosen: the families
                family_key = key[:, :family_k] * VOCAB
                found = torch.searchsorted(self.keys, family_key).clamp(max=len(self.keys) - 1)
                family_items = self.items[found].masked_fill(~score[:, :family_k].isfinite(), -1)
        found = torch.searchsorted(self.keys, key[:, :k]).clamp(max=len(self.keys) - 1)
        items = self.items[found].masked_fill(~score[:, :k].isfinite(), -1)
        return items, family_items
