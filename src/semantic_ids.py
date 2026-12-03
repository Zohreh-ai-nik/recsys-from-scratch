"""Semantic IDs by residual k-means: 3 levels x 256 clusters + 1 de-duplication digit.

Two versions: "text" (512-d) and "imgtext" (image and text concatenated, 1,024-d).
Fitted on every article, including cold ones: their photo and text are assumed known
(see notes/decisions.md). No purchase data is used.

Output: data/processed/semantic_ids.parquet
Usage: python src/semantic_ids.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent


def _assign(x: torch.Tensor, centres: torch.Tensor):
    """Nearest centre and squared distance for every row, in chunks to save memory."""
    parts = [torch.cdist(chunk, centres).min(dim=1) for chunk in x.split(8192)]
    return (torch.cat([p.indices for p in parts]),
            torch.cat([p.values for p in parts]) ** 2)


def kmeans(x: np.ndarray, k: int, seed: int, iters: int = 50):
    """k-means with k-means++ start (CPU, deterministic). Returns (centres, labels).
    An empty cluster is restarted at the point that is currently worst served."""
    data = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    gen = torch.Generator().manual_seed(seed)
    n = len(data)
    centres = data[torch.randint(n, (1,), generator=gen)]
    nearest = ((data - centres[0]) ** 2).sum(1)
    for _ in range(k - 1):
        weights = nearest if nearest.sum() > 0 else torch.ones(n)
        pick = torch.multinomial(weights / weights.sum(), 1, generator=gen)
        centres = torch.cat([centres, data[pick]])
        nearest = torch.minimum(nearest, ((data - data[pick]) ** 2).sum(1))

    labels = None
    for _ in range(iters):
        new, dist = _assign(data, centres)
        if labels is not None and torch.equal(new, labels):
            break
        labels = new
        counts = torch.bincount(labels, minlength=k)
        sums = torch.zeros_like(centres).index_add_(0, labels, data)
        centres = sums / counts.clamp(min=1)[:, None]
        empty = (counts == 0).nonzero().flatten()
        if len(empty):
            centres[empty] = data[dist.topk(len(empty)).indices]
    return centres.numpy(), _assign(data, centres)[0].numpy()


def residual_kmeans(x: np.ndarray, levels: int = 3, k: int = 256, seed: int = 0):
    """Cluster, subtract the centre, cluster what is left, and repeat.
    Returns (codes[n, levels], mean squared residual after each level)."""
    residual = np.asarray(x, dtype=np.float32).copy()
    codes, errors = [], []
    for level in range(levels):
        centres, labels = kmeans(residual, k, seed + level)
        residual -= centres[labels]
        codes.append(labels)
        errors.append(float((residual ** 2).sum(1).mean()))
    return np.stack(codes, axis=1), errors


def add_dedup_digit(codes: np.ndarray, seed: int) -> np.ndarray:
    """Append a 4th digit numbering the articles that share the first three.

    The numbering order is random: article ids grow over time, so numbering by id
    would hand new (cold) items systematically larger, never-trained digits.
    """
    order = np.random.default_rng(seed).permutation(len(codes))
    shuffled = pd.DataFrame(codes[order])
    digit = np.empty(len(codes), dtype=np.int64)
    digit[order] = shuffled.groupby(list(shuffled.columns)).cumcount().to_numpy()
    return np.column_stack([codes, digit])


def fill_missing_images(image: np.ndarray, text: np.ndarray, has_image: np.ndarray) -> np.ndarray:
    """Use the text vector where there is no image, so those items do not cluster on zeros."""
    return np.where(has_image[:, None], image, text)


def main() -> None:
    e = np.load(ROOT / "data/processed/fashionclip.npz")
    text, has = e["text"], e["has_image"]
    versions = {
        "text": text,
        "imgtext": np.concatenate([fill_missing_images(e["image"], text, has), text], axis=1),
    }
    table = pd.DataFrame({"article_id": e["article_id"], "image_missing": ~has})
    train_items = pd.read_parquet(ROOT / "data/processed/train.parquet")["article_id"].unique()
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    seen = table["article_id"].isin(train_items).to_numpy()
    cold = table["article_id"].isin(test.loc[test.is_cold, "article_id"]).to_numpy()

    for name, x in versions.items():
        codes, errors = residual_kmeans(x)
        full = add_dedup_digit(codes, seed=0)
        for level in range(4):
            table[f"{name}_c{level + 1}"] = full[:, level]

        print(f"\n== {name} ({x.shape[1]}-d)  residual error by level: "
              + ", ".join(f"{v:.3f}" for v in errors))
        for level in range(3):
            sizes = np.bincount(codes[:, level], minlength=256)
            print(f"  level {level + 1}: {(sizes > 0).sum()}/256 clusters used, "
                  f"size min {sizes.min()} median {int(np.median(sizes))} max {sizes.max()}")
        group = pd.DataFrame(codes).value_counts()
        print(f"  distinct 3-digit codes {len(group):,} of {len(codes):,} articles; "
              f"articles sharing a code {group[group > 1].sum():,}; extra codes needed "
              f"{len(codes) - len(group):,}; largest group {group.max()}")
        for length in (1, 2, 3):
            known = set(map(tuple, codes[seen, :length]))
            share = np.mean([tuple(c) in known for c in codes[cold, :length]])
            print(f"  cold test items whose first {length} digit(s) occur in sampled train: {share:.1%}")

    table.to_parquet(ROOT / "data/processed/semantic_ids.parquet", index=False)
    print(f"\nsaved {len(table):,} rows; cold test items checked: {cold.sum()}")


if __name__ == "__main__":
    main()
