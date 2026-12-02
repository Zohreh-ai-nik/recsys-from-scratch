"""Evaluate baselines on data/processed/{train,test}.parquet.

Usage (from the repo root): python src/run_baselines.py
"""
from pathlib import Path

import pandas as pd

from baselines import item_similarity_recs, popularity_recs
from metrics import evaluate

K = 12
ROOT = Path(__file__).resolve().parent.parent  # works from any folder


def main() -> None:
    train = pd.read_parquet(ROOT / "data/processed/train.parquet")
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    customers = test["customer_id"].unique().tolist()

    models = {
        "popularity (all time)": popularity_recs(train, customers, K),
        "popularity (last 28d)": popularity_recs(train, customers, K, last_days=28),
        "popularity (last 14d)": popularity_recs(train, customers, K, last_days=14),
        "popularity (last 7d)": popularity_recs(train, customers, K, last_days=7),
        "popularity (last 3d)": popularity_recs(train, customers, K, last_days=3),
        "item-similarity": item_similarity_recs(train, customers, K),
    }

    rows = []
    for name, recs in models.items():
        res = evaluate(recs, test, k=K)
        for seg in ("all", "warm", "cold"):
            rows.append({"model": name, "segment": seg, **res[seg]})
    table = pd.DataFrame(rows).pivot(index="model", columns="segment", values=["recall", "ndcg"])
    print(f"Recall@{K} / NDCG@{K}  (test customers: {len(customers):,})")
    print(table.round(4).to_string())
    print()
    print(pd.DataFrame(rows).query("model == 'popularity (all time)'")[["segment", "n_users"]].to_string(index=False))


if __name__ == "__main__":
    main()
