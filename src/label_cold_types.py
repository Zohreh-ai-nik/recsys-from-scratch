"""Write data/processed/cold_types.csv: one row per test article.

Uses the FULL training history (all customers). Does not change the split.

Usage: python src/label_cold_types.py
"""
from pathlib import Path

import pandas as pd

from split import cold_type, time_split

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    tx = pd.read_csv(ROOT / "data/raw/transactions_train.csv",
                     usecols=["t_dat", "article_id"], dtype={"article_id": str},
                     parse_dates=["t_dat"])
    train, _ = time_split(tx, test_days=14)
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    test = test.assign(kind=cold_type(test, train))
    assert (test["is_cold"] == (test["kind"] != "warm")).all()  # same cold definition

    items = test.drop_duplicates("article_id")[["article_id", "kind"]]
    items.to_csv(ROOT / "data/processed/cold_types.csv", index=False)
    print("items:\n", items["kind"].value_counts().to_string())
    print("rows:\n", test["kind"].value_counts().to_string())
    print("customers:\n", test.groupby("kind")["customer_id"].nunique().to_string())


if __name__ == "__main__":
    main()
