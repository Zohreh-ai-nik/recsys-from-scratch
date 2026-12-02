"""Sanity check: do nearest neighbours in FashionCLIP space look alike?

For 2,000 random articles, report how often the 10 nearest neighbours share the
product type, ignoring other colours of the same product (those are too easy).
Also report coverage of the cold test items.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
e = np.load(ROOT / "data/processed/fashionclip.npz")
art = pd.read_csv(ROOT / "data/raw/articles.csv", dtype={"article_id": str})
assert (art["article_id"].to_numpy() == e["article_id"]).all()
kind, product, has = art["product_type_name"].to_numpy(), art["product_code"].to_numpy(), e["has_image"]

pool = np.flatnonzero(has)
queries = np.random.default_rng(0).choice(pool, 2000, replace=False)
chance = np.mean([(kind[pool] == kind[q]).mean() for q in queries])
print(f"chance same product type: {chance:.1%}")
both = np.concatenate([e["image"], e["text"]], axis=1) / np.sqrt(2)
for name, x in [("image", e["image"]), ("text", e["text"]), ("image+text", both)]:
    sims = x[queries] @ x[pool].T
    sims[product[queries][:, None] == product[pool][None, :]] = -np.inf
    top = pool[np.argpartition(-sims, 10, axis=1)[:, :10]]
    note = "  (product type is written in the text, so this is easy)" if "text" in name else ""
    print(f"{name:10s} neighbours with same type: {(kind[top] == kind[queries][:, None]).mean():.1%}{note}")

test = pd.read_parquet(ROOT / "data/processed/test.parquet")
cold = test.loc[test["is_cold"], "article_id"].unique()
with_image = art.set_index("article_id").index[has]
print(f"cold test items: {len(cold):,}, with image: {np.isin(cold, with_image).sum():,}")
