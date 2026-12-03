"""Time-based split and cold-item labelling for the H&M transactions.

Rules (from CLAUDE.md): split by time only, never train on future data,
and report warm (seen) vs cold (new) items separately.
"""
import pandas as pd


def time_split(df: pd.DataFrame, test_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split transactions into (train, test) by date.

    Test = the last `test_days` calendar days of the data.
    Train = everything before that. No row is in both.
    """
    cutoff = df["t_dat"].max() - pd.Timedelta(days=test_days)
    train = df[df["t_dat"] <= cutoff]
    test = df[df["t_dat"] > cutoff]
    return train, test


def label_cold(test: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    """Return a boolean Series (same index as `test`): True if the row's item
    never appears in `train`.

    Warm/cold is decided from `train` only, so test data cannot leak in.
    """
    seen_items = set(train["article_id"])
    return ~test["article_id"].isin(seen_items)


def sample_customers(df: pd.DataFrame, n: int, seed: int) -> list[str]:
    """Pick `n` distinct customer ids at random (reproducible via `seed`).

    If the data has fewer than `n` customers, return all of them.
    """
    customers = pd.Series(df["customer_id"].unique())
    if n >= len(customers):
        return customers.tolist()
    return customers.sample(n=n, random_state=seed).tolist()


def cold_type(test: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    """Label each test row "warm", "new_colour" or "new_product".

    Both new_* kinds are cold (article never sold in train). "new_colour" means
    another article with the same product code (first 7 digits of article_id)
    was sold in train. Pass the FULL train, as for label_cold.
    """
    cold = label_cold(test, train)
    seen_products = set(train["article_id"].str[:7])
    known_product = test["article_id"].str[:7].isin(seen_products)
    kind = pd.Series("warm", index=test.index)
    kind[cold & known_product] = "new_colour"
    kind[cold & ~known_product] = "new_product"
    return kind


def has_history(test: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    """True for test rows whose customer bought something in `train`."""
    return test["customer_id"].isin(set(train["customer_id"]))
