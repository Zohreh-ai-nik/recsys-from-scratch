import numpy as np
import torch

from content import history_scores, per_customer_mean, rank_in_group

ITEMS = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])


def test_history_scores_mean_and_max():
    mean = history_scores(ITEMS, [0, 1], ITEMS, agg="mean", last_n=5)
    best = history_scores(ITEMS, [0, 1], ITEMS, agg="max", last_n=5)
    assert torch.allclose(mean, torch.tensor([0.5, 0.5, 0.7]))
    assert torch.allclose(best, torch.tensor([1.0, 1.0, 0.8]))


def test_history_scores_uses_only_the_most_recent_items():
    got = history_scores(ITEMS, [0, 1], ITEMS, agg="mean", last_n=1)  # oldest first
    assert torch.allclose(got, torch.tensor([0.0, 1.0, 0.8]))


def test_rank_in_group_counts_only_group_members():
    scores = torch.tensor([0.9, 0.5, 0.7, 0.99])
    assert rank_in_group(scores, np.array([0, 1, 2]), target=1) == 3
    assert rank_in_group(scores, np.array([1]), target=1) == 1


def test_per_customer_mean_weights_customers_equally():
    assert per_customer_mean(["a", "a", "b"], [1.0, 0.0, 1.0]) == 0.75
