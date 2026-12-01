"""Build the Day-1 dataset: time split on the FULL data, then sample customers.

Order matters:
  1. split by time on all customers
  2. label cold items against the FULL train (so "cold" = truly new to the catalogue)
  3. only then keep the sampled customers

Usage: python src/make_dataset.py --test-days 14 --n-customers 50000
"""
import argparse
from pathlib import Path

import pandas as pd

from split import label_cold, sample_customers, time_split


def main(raw: Path, out: Path, test_days: int, n_customers: int, seed: int) -> None:
    tx = pd.read_csv(
        raw / "transactions_train.csv",
        usecols=["t_dat", "customer_id", "article_id"],
        dtype={"article_id": str},  # keep leading zeros
        parse_dates=["t_dat"],
    )

    # 1 + 2: split and label on the full data
    train, test = time_split(tx, test_days=test_days)
    test = test.assign(is_cold=label_cold(test, train))
    print(f"full:   train {len(train):,} rows | test {len(test):,} rows | "
          f"cold rows {test.is_cold.mean():.1%} | "
          f"cold items {test.drop_duplicates('article_id').is_cold.mean():.1%}")

    # 3: sample customers (from everyone seen in the data)
    keep = set(sample_customers(tx, n=n_customers, seed=seed))
    train_s = train[train.customer_id.isin(keep)]
    test_s = test[test.customer_id.isin(keep)]

    # leakage guard: nothing in test may be earlier than the end of train
    assert train_s.t_dat.max() < test_s.t_dat.min()

    out.mkdir(parents=True, exist_ok=True)
    train_s.to_parquet(out / "train.parquet", index=False)
    test_s.to_parquet(out / "test.parquet", index=False)
    print(f"sample: train {len(train_s):,} rows | test {len(test_s):,} rows | "
          f"cold rows {test_s.is_cold.sum():,} ({test_s.is_cold.mean():.1%}) | "
          f"test customers {test_s.customer_id.nunique():,}")
    print(f"train {train_s.t_dat.min().date()}..{train_s.t_dat.max().date()} | "
          f"test {test_s.t_dat.min().date()}..{test_s.t_dat.max().date()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--test-days", type=int, default=14)
    p.add_argument("--n-customers", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    main(a.raw, a.out, a.test_days, a.n_customers, a.seed)
