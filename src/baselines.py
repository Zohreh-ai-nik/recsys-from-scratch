"""Non-learned baselines every model is compared against (same split, same metrics)."""
import pandas as pd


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
