import pandas as pd
import pytest

from baselines import item_similarity_recs, popularity_recs


def make_train(rows):
    df = pd.DataFrame(rows, columns=["customer_id", "t_dat", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


@pytest.fixture
def train():
    # Cluster 1: A,B,C bought together. Cluster 2: D,E bought together.
    # A-B are the strongest pair (2 shared buyers), A-C weaker (1).
    return make_train(
        [
            ("u1", "2020-01-01", "A"), ("u1", "2020-01-01", "B"),
            ("u2", "2020-01-02", "A"), ("u2", "2020-01-02", "B"),
            ("u3", "2020-01-03", "A"), ("u3", "2020-01-03", "C"),
            ("u4", "2020-01-04", "D"), ("u4", "2020-01-04", "E"),
            ("u6", "2020-01-05", "A"),  # has only bought A
        ]
    )


def test_recommends_most_similar_items_first(train):
    recs = item_similarity_recs(train, ["u6"], k=2)["u6"]
    # cosine(A,B) = 2/sqrt(3*2) ~ 0.82 > cosine(A,C) = 1/sqrt(3*1) ~ 0.58
    assert recs == ["B", "C"]


def test_does_not_recommend_unrelated_cluster_before_related_items(train):
    recs = item_similarity_recs(train, ["u6"], k=3)["u6"]
    assert recs[:2] == ["B", "C"]


def test_customer_without_history_gets_recent_popularity(train):
    recs = item_similarity_recs(train, ["new_customer"], k=3, fallback_days=14)
    expected = popularity_recs(train, ["new_customer"], k=3, last_days=14)
    assert recs["new_customer"] == expected["new_customer"]


def test_pads_with_popularity_when_few_items_have_a_score(train):
    recs = item_similarity_recs(train, ["u6"], k=5)["u6"]
    assert recs[:2] == ["B", "C"]
    assert len(recs) == 5
    assert len(set(recs)) == 5  # no duplicates after padding


def test_every_customer_gets_exactly_k_unique_items(train):
    out = item_similarity_recs(train, ["u1", "u4", "u6", "nobody"], k=4)
    for recs in out.values():
        assert len(recs) == 4
        assert len(set(recs)) == 4


def test_never_recommends_item_absent_from_train(train):
    out = item_similarity_recs(train, ["u1", "u6", "nobody"], k=5)
    train_items = set(train["article_id"])
    for recs in out.values():
        assert set(recs) <= train_items


def test_recent_purchases_are_weighted_more():
    # X-P and Y-Q are equally strong pairs. v bought X long ago and Y most recently.
    train = make_train(
        [
            ("u1", "2020-01-01", "X"), ("u1", "2020-01-01", "P"),
            ("u2", "2020-01-01", "X"), ("u2", "2020-01-01", "P"),
            ("u3", "2020-01-01", "Y"), ("u3", "2020-01-01", "Q"),
            ("u4", "2020-01-01", "Y"), ("u4", "2020-01-01", "Q"),
            ("v", "2020-01-02", "X"),
            ("v", "2020-01-05", "Y"),
        ]
    )
    recs = item_similarity_recs(train, ["v"], k=4, recent_n=1, recent_weight=10.0)["v"]
    assert recs.index("Q") < recs.index("P")  # Y is the recent one -> its neighbour wins


def test_rebuying_is_allowed(train):
    # u1 already bought A and B; they are similar to each other, so they may be recommended again
    recs = item_similarity_recs(train, ["u1"], k=3)["u1"]
    assert "A" in recs or "B" in recs


def test_is_deterministic(train):
    a = item_similarity_recs(train, ["u6", "u1"], k=5)
    b = item_similarity_recs(train, ["u6", "u1"], k=5)
    assert a == b
