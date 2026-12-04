"""Content-based ranking with item embeddings (no training)."""
import numpy as np
import pandas as pd
import torch


def history_scores(items: torch.Tensor, history: list[int], candidates: torch.Tensor,
                   agg: str, last_n: int) -> torch.Tensor:
    """Score each candidate by cosine similarity to the customer's last `last_n`
    items (rows of `items`, oldest first). Vectors must be L2-normalised."""
    sims = candidates @ items[history[-last_n:]].T
    return sims.mean(1) if agg == "mean" else sims.max(1).values


def rank_in_group(scores: torch.Tensor, group: np.ndarray, target: int) -> int:
    """1-based rank of `target` among the candidates listed in `group`."""
    return 1 + int((scores[torch.as_tensor(group, device=scores.device)] > scores[target]).sum())


def per_customer_mean(customers: list[str], values: list[float]) -> float:
    """Average within each customer first, then over customers (as recall does)."""
    return float(pd.Series(values).groupby(pd.Series(customers)).mean().mean())
