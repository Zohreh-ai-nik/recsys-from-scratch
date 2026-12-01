import math

import pandas as pd
import pytest

from metrics import evaluate, ndcg_at_k, recall_at_k


# ---------- recall_at_k ----------

def test_recall_counts_hits_over_truth_size():
    # 2 of the 4 relevant items are in the top 3
    assert recall_at_k(["a", "b", "c"], {"a", "c", "z", "y"}, k=3) == 0.5


def test_recall_ignores_items_beyond_k():
    # "c" is the relevant one but sits at rank 3, outside top 2
    assert recall_at_k(["a", "b", "c"], {"c"}, k=2) == 0.0


def test_recall_denominator_is_full_truth_size_even_if_truth_larger_than_k():
    recs = [f"i{n}" for n in range(12)]
    truth = {f"i{n}" for n in range(20)}
    assert recall_at_k(recs, truth, k=12) == pytest.approx(12 / 20)


def test_recall_counts_duplicate_recommendations_once():
    # a repeated item must not be counted as two hits
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, k=3) == 1.0


def test_recall_with_fewer_recs_than_k_is_fine():
    assert recall_at_k(["a"], {"a", "b"}, k=12) == 0.5


def test_recall_with_empty_recs_is_zero():
    assert recall_at_k([], {"a"}, k=12) == 0.0


def test_recall_with_empty_truth_raises():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), k=12)


# ---------- ndcg_at_k ----------

def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, k=2) == pytest.approx(1.0)


def test_ndcg_no_hit_is_zero():
    assert ndcg_at_k(["x", "y"], {"a"}, k=2) == 0.0


def test_ndcg_hit_at_rank_two_is_discounted():
    # DCG = 1/log2(2+1); IDCG = 1/log2(1+1) = 1
    assert ndcg_at_k(["a", "b"], {"b"}, k=2) == pytest.approx(1 / math.log2(3))


def test_ndcg_earlier_hit_scores_higher_than_later_hit():
    assert ndcg_at_k(["b", "a"], {"b"}, k=2) > ndcg_at_k(["a", "b"], {"b"}, k=2)


def test_ndcg_two_hits_at_ranks_one_and_three():
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["a", "x", "c"], {"a", "c"}, k=3) == pytest.approx(dcg / idcg)


def test_ndcg_ignores_hits_beyond_k():
    assert ndcg_at_k(["x", "y", "a"], {"a"}, k=2) == 0.0


def test_ndcg_ideal_uses_min_of_truth_size_and_k():
    # 12 hits out of a truth of 20 is the best possible top-12 -> NDCG 1.0
    recs = [f"i{n}" for n in range(12)]
    truth = {f"i{n}" for n in range(20)}
    assert ndcg_at_k(recs, truth, k=12) == pytest.approx(1.0)


def test_ndcg_counts_duplicate_recommendations_once():
    assert ndcg_at_k(["a", "a", "b"], {"a", "b"}, k=3) == pytest.approx(
        (1 / math.log2(2) + 1 / math.log2(3)) / (1 / math.log2(2) + 1 / math.log2(3))
    )


def test_ndcg_with_empty_truth_raises():
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], set(), k=12)


# ---------- evaluate (all / warm / cold) ----------

@pytest.fixture
def test_df():
    # u1 bought A (warm) and C (cold); u2 bought B (warm); u3 bought D (cold)
    return pd.DataFrame(
        {
            "customer_id": ["u1", "u1", "u2", "u3"],
            "article_id": ["A", "C", "B", "D"],
            "is_cold": [False, True, False, True],
        }
    )


@pytest.fixture
def recs():
    return {"u1": ["A", "B"], "u2": ["B", "A"], "u3": ["A", "B"]}


def test_evaluate_all_segment(test_df, recs):
    res = evaluate(recs, test_df, k=2)
    # u1: 1 of 2 truth items -> 0.5 ; u2: 1.0 ; u3: 0.0
    assert res["all"]["recall"] == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert res["all"]["n_users"] == 3


def test_evaluate_warm_segment_uses_only_warm_truth(test_df, recs):
    res = evaluate(recs, test_df, k=2)
    # u3 has no warm purchases -> skipped. u1 truth {A}: 1.0, u2 truth {B}: 1.0
    assert res["warm"]["n_users"] == 2
    assert res["warm"]["recall"] == pytest.approx(1.0)


def test_evaluate_cold_segment_uses_only_cold_truth(test_df, recs):
    res = evaluate(recs, test_df, k=2)
    # u2 has no cold purchases -> skipped. u1 truth {C}: 0, u3 truth {D}: 0
    assert res["cold"]["n_users"] == 2
    assert res["cold"]["recall"] == 0.0
    assert res["cold"]["ndcg"] == 0.0


def test_evaluate_user_missing_from_recs_counts_as_zero_not_dropped(test_df, recs):
    del recs["u3"]
    res = evaluate(recs, test_df, k=2)
    assert res["all"]["n_users"] == 3
    assert res["cold"]["n_users"] == 2


def test_evaluate_has_ndcg_for_every_segment(test_df, recs):
    res = evaluate(recs, test_df, k=2)
    for seg in ("all", "warm", "cold"):
        assert set(res[seg]) == {"recall", "ndcg", "n_users"}
