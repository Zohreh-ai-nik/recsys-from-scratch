from families import to_families


def test_to_families_keeps_rank_order_dedupes_and_cuts():
    family = {"a": "1", "b": "1", "c": "2", "d": "3"}
    assert to_families({"u": ["a", "b", "c", "d"]}, family, k=2) == {"u": ["1", "2"]}


def test_to_families_short_list_stays_short():
    assert to_families({"u": ["a", "b"]}, {"a": "1", "b": "1"}, k=12) == {"u": ["1"]}
