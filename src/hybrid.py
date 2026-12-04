"""Ways of putting new items into a recommendation list."""


def slot_split(warm: list[str], new: list[str], w: int, k: int = 12) -> list[str]:
    """First w items of `warm`, then the top items of `new` not already picked, up
    to k. If `new` runs out, more warm items fill the gap."""
    out = list(dict.fromkeys(warm))[:w]
    out += [a for a in dict.fromkeys(new) if a not in out][:k - len(out)]
    out += [a for a in dict.fromkeys(warm) if a not in out][:k - len(out)]
    return out


def best_new_per_family(families: list[str], new_members: dict[str, list[str]],
                        score: dict[str, float]) -> list[str]:
    """The most similar new item of each family that has one, in family order."""
    return [max(new_members[f], key=score.__getitem__) for f in families if f in new_members]
