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
