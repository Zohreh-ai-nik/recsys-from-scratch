import pandas as pd

from baselines import popularity_recs


def _train():
    rows = [
        ("c1", "2020-01-01", "A"),
        ("c2", "2020-01-02", "A"),
        ("c3", "2020-01-03", "A"),
        ("c1", "2020-01-04", "B"),
        ("c2", "2020-01-05", "B"),
        ("c3", "2020-01-10", "C"),
        ("c1", "2020-01-10", "C"),
        ("c2", "2020-01-10", "C"),
        ("c3", "2020-01-10", "D"),
    ]
    df = pd.DataFrame(rows, columns=["customer_id", "t_dat", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


def test_popularity_returns_most_bought_items_first():
    recs = popularity_recs(_train(), customers=["c1"], k=3)
    assert recs["c1"] == ["A", "C", "B"]  # A:3, C:3 (tie -> alphabetical), B:2


def test_popularity_gives_every_customer_the_same_list():
    recs = popularity_recs(_train(), customers=["c1", "zz"], k=2)
    assert recs["c1"] == recs["zz"]  # including customers not in train


def test_popularity_list_has_length_k():
    assert len(popularity_recs(_train(), ["c1"], k=2)["c1"]) == 2


def test_popularity_last_days_only_counts_recent_purchases():
    # last 1 day of train = 2020-01-10 only -> C:3, D:1
    recs = popularity_recs(_train(), ["c1"], k=2, last_days=1)
    assert recs["c1"] == ["C", "D"]


def test_popularity_only_recommends_items_seen_in_train():
    train = _train()
    recs = popularity_recs(train, ["c1"], k=12)["c1"]
    assert set(recs) <= set(train["article_id"])
