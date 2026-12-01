"""Ranking metrics (Recall@K, NDCG@K) with a warm / cold breakdown.

Conventions (locked in by tests/test_metrics.py):
- `recs` is a ranked list of item ids, best first.
- `truth` is the set of items the customer actually bought in the test window.
- Duplicates in `recs` are removed (first occurrence kept) BEFORE cutting to K.
- Empty truth is an error: the metric is undefined, callers must skip such customers.
"""
import math

import pandas as pd


def _top_k(recs: list[str], k: int) -> list[str]:
    """Drop duplicates (keep first), then keep the first k."""
    return list(dict.fromkeys(recs))[:k]


def recall_at_k(recs: list[str], truth: set[str], k: int = 12) -> float:
    """hits in top-k / number of truth items."""
    if not truth:
        raise ValueError("truth is empty: Recall is undefined")
    hits = sum(1 for item in _top_k(recs, k) if item in truth)
    return hits / len(truth)


def ndcg_at_k(recs: list[str], truth: set[str], k: int = 12) -> float:
    """DCG of the top-k list / DCG of the best possible top-k list.

    A hit at rank r (1-based) gains 1 / log2(r + 1).
    The best possible list has min(len(truth), k) hits at ranks 1, 2, ...
    """
    if not truth:
        raise ValueError("truth is empty: NDCG is undefined")
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, item in enumerate(_top_k(recs, k), start=1)
        if item in truth
    )
    ideal_hits = min(len(truth), k)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


def _segment_scores(
    recs: dict[str, list[str]], purchases: pd.DataFrame, k: int
) -> dict[str, float]:
    """Mean Recall@k / NDCG@k over customers that have >= 1 purchase in `purchases`."""
    truth_by_customer = purchases.groupby("customer_id")["article_id"].apply(set)
    if len(truth_by_customer) == 0:
        return {"recall": float("nan"), "ndcg": float("nan"), "n_users": 0}
    recalls, ndcgs = [], []
    for customer, truth in truth_by_customer.items():
        user_recs = recs.get(customer, [])  # no recs -> counts as a miss, not dropped
        recalls.append(recall_at_k(user_recs, truth, k))
        ndcgs.append(ndcg_at_k(user_recs, truth, k))
    return {
        "recall": sum(recalls) / len(recalls),
        "ndcg": sum(ndcgs) / len(ndcgs),
        "n_users": len(recalls),
    }


def evaluate(
    recs: dict[str, list[str]], test: pd.DataFrame, k: int = 12
) -> dict[str, dict[str, float]]:
    """Score `recs` on the test set, overall and split by warm / cold items.

    `test` needs columns: customer_id, article_id, is_cold.
    The model ranks ALL items; for the cold score the truth is just that
    customer's cold purchases (warm score: just the warm ones).
    """
    return {
        "all": _segment_scores(recs, test, k),
        "warm": _segment_scores(recs, test[~test["is_cold"]], k),
        "cold": _segment_scores(recs, test[test["is_cold"]], k),
    }
