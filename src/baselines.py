"""Non-learned baselines every model is compared against (same split, same metrics)."""
import numpy as np
import pandas as pd
from scipy import sparse


def popularity_recs(
    train: pd.DataFrame,
    customers: list[str],
    k: int = 12,
    last_days: int | None = None,
) -> dict[str, list[str]]:
    """Recommend the k most-bought items to every customer (same list for all).

    last_days: if set, count only purchases in the final `last_days` days of
    train (fashion trends fast, so recent best-sellers are usually stronger).
    Ties are broken alphabetically by article_id so results are deterministic.
    """
    counts_source = train
    if last_days is not None:
        cutoff = train["t_dat"].max() - pd.Timedelta(days=last_days)
        counts_source = train[train["t_dat"] > cutoff]
    counts = counts_source["article_id"].value_counts()
    ranked = (
        counts.rename_axis("article_id")
        .reset_index(name="n")
        .sort_values(["n", "article_id"], ascending=[False, True])
    )
    top = ranked["article_id"].head(k).tolist()
    return {c: top for c in customers}


def item_similarity_recs(
    train: pd.DataFrame,
    customers: list[str],
    k: int = 12,
    recent_n: int = 5,
    recent_weight: float = 3.0,
    fallback_days: int = 14,
    batch_size: int = 500,
) -> dict[str, list[str]]:
    """Personalised item-to-item recommendations from co-purchases.

    1. Binary customer x item matrix X from train.
    2. Item similarity = cosine of item columns: S_ij = c_ij / sqrt(n_i * n_j),
       where c_ij = customers who bought both and n_i = customers who bought i.
       The diagonal is zeroed (an item does not vouch for itself), but items the
       customer already bought are NOT filtered out, so re-buying is allowed.
    3. Customer score for item j = sum_i w_i * S_ij over their history, where
       w_i = recent_weight for their `recent_n` most recent purchases, else 1.
    4. Top-k scored items; if fewer than k have a positive score, pad with
       recent popularity. Customers with no history get recent popularity.

    Only items seen in train can be recommended, so cold items never appear.
    """
    # --- customer-item weights (recent purchases count more) ---
    df = train.sort_values("t_dat", kind="stable")[["customer_id", "article_id", "t_dat"]]
    steps_from_end = df.groupby("customer_id").cumcount(ascending=False)
    df = df.assign(w=np.where(steps_from_end < recent_n, recent_weight, 1.0))
    weights = df.groupby(["customer_id", "article_id"], sort=True)["w"].max().reset_index()

    cust_codes, cust_index = pd.factorize(weights["customer_id"], sort=True)
    item_codes, item_index = pd.factorize(weights["article_id"], sort=True)  # sorted -> ties alphabetical
    n_cust, n_items = len(cust_index), len(item_index)

    W = sparse.csr_matrix((weights["w"].to_numpy(), (cust_codes, item_codes)), shape=(n_cust, n_items))
    X = W.copy()
    X.data[:] = 1.0

    # --- item-item cosine similarity ---
    C = (X.T @ X).tocsr()
    item_counts = C.diagonal().copy()
    C.setdiag(0)
    C.eliminate_zeros()
    inv_sqrt = sparse.diags(1.0 / np.sqrt(item_counts))
    S = (inv_sqrt @ C @ inv_sqrt).tocsr()

    # --- fallback / padding list: recent popularity (longer than k so padding never runs dry) ---
    pop = popularity_recs(train, ["_"], k=2 * k, last_days=fallback_days)["_"]

    cust_pos = {c: i for i, c in enumerate(cust_index)}
    known = [c for c in customers if c in cust_pos]
    out: dict[str, list[str]] = {c: pop[:k] for c in customers}  # default: no history

    for start in range(0, len(known), batch_size):
        batch = known[start : start + batch_size]
        scores = (W[[cust_pos[c] for c in batch]] @ S).toarray()
        for c, row in zip(batch, scores):
            top = np.argsort(-row, kind="stable")[:k]
            recs = [item_index[j] for j in top if row[j] > 0]
            for item in pop:  # pad
                if len(recs) >= k:
                    break
                if item not in recs:
                    recs.append(item)
            out[c] = recs
    return out
