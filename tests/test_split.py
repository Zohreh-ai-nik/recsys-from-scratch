import pandas as pd
import pytest

from split import label_cold, sample_customers, time_split


@pytest.fixture
def tx():
    """Tiny transactions table: 10 days, 4 customers, article_ids as strings."""
    rows = [
        # customer, date, article
        ("c1", "2020-01-01", "0001"),
        ("c1", "2020-01-03", "0002"),
        ("c2", "2020-01-05", "0001"),
        ("c2", "2020-01-08", "0003"),  # 0003 first appears in the test window
        ("c3", "2020-01-09", "0002"),
        ("c3", "2020-01-10", "0004"),  # 0004 first appears in the test window
        ("c4", "2020-01-10", "0001"),
    ]
    df = pd.DataFrame(rows, columns=["customer_id", "t_dat", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


# ---------- time_split ----------

def test_split_has_no_time_overlap(tx):
    train, test = time_split(tx, test_days=3)
    assert train["t_dat"].max() < test["t_dat"].min()


def test_split_keeps_every_row_exactly_once(tx):
    train, test = time_split(tx, test_days=3)
    assert len(train) + len(test) == len(tx)


def test_test_window_is_last_n_days(tx):
    # last date is 2020-01-10; a 3-day window is Jan 8, 9, 10
    train, test = time_split(tx, test_days=3)
    assert test["t_dat"].min() == pd.Timestamp("2020-01-08")
    assert test["t_dat"].max() == pd.Timestamp("2020-01-10")
    assert train["t_dat"].max() == pd.Timestamp("2020-01-05")


def test_split_does_not_modify_input(tx):
    before = tx.copy()
    time_split(tx, test_days=3)
    pd.testing.assert_frame_equal(tx, before)


# ---------- label_cold ----------

def test_item_seen_in_train_is_warm_and_unseen_is_cold(tx):
    train, test = time_split(tx, test_days=3)
    is_cold = label_cold(test, train)
    by_item = dict(zip(test["article_id"], is_cold))
    assert by_item["0002"] is False or by_item["0002"] == False  # in train
    assert by_item["0003"] == True   # only in test
    assert by_item["0004"] == True   # only in test
    assert by_item["0001"] == False  # in train


def test_cold_label_aligned_with_test_rows(tx):
    train, test = time_split(tx, test_days=3)
    is_cold = label_cold(test, train)
    assert len(is_cold) == len(test)
    assert (is_cold.index == test.index).all()


def test_item_only_in_test_is_never_counted_as_warm_via_test_data(tx):
    # leakage guard: warm/cold must be decided from TRAIN only
    train, test = time_split(tx, test_days=3)
    is_cold = label_cold(test, train)
    train_items = set(train["article_id"])
    for item, cold in zip(test["article_id"], is_cold):
        assert cold == (item not in train_items)


# ---------- sample_customers ----------

def test_sample_returns_n_distinct_customers_from_the_data(tx):
    ids = sample_customers(tx, n=2, seed=0)
    assert len(ids) == 2
    assert set(ids) <= set(tx["customer_id"])


def test_sample_is_reproducible_with_same_seed(tx):
    assert set(sample_customers(tx, n=2, seed=1)) == set(sample_customers(tx, n=2, seed=1))


def test_sample_larger_than_population_returns_everyone(tx):
    assert set(sample_customers(tx, n=100, seed=0)) == set(tx["customer_id"])


def test_cold_items_split_into_new_colour_and_new_product():
    from split import cold_type

    # article_id = 7-digit product code + 3-digit colour variant
    train = pd.DataFrame({"article_id": ["0000001001", "0000002001"]})
    test = pd.DataFrame(
        {"article_id": ["0000001001", "0000001002", "0000003001"]}, index=[5, 6, 7]
    )
    out = cold_type(test, train)
    assert out.tolist() == ["warm", "new_colour", "new_product"]
    assert out.index.tolist() == [5, 6, 7]


def test_has_history_flags_test_rows_of_customers_seen_in_train():
    from split import has_history

    train = pd.DataFrame({"customer_id": ["a"]})
    test = pd.DataFrame({"customer_id": ["a", "new"]}, index=[3, 4])
    assert has_history(test, train).tolist() == [True, False]
