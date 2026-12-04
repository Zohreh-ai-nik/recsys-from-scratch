"""Turn a ranked list of articles into a ranked list of Semantic ID families."""


def to_families(recs: dict[str, list[str]], family: dict[str, str], k: int = 12) -> dict[str, list[str]]:
    """First k different families, in the order their first article appears."""
    return {c: list(dict.fromkeys(family[a] for a in items))[:k] for c, items in recs.items()}
