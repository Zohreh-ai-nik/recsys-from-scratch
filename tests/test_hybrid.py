from hybrid import best_new_per_family, slot_split


def test_slot_split_gives_warm_the_first_w_slots():
    assert slot_split(["a", "b", "c", "d"], ["x", "y", "z"], w=2, k=4) == ["a", "b", "x", "y"]


def test_slot_split_excludes_items_the_warm_model_picked():
    assert slot_split(["a", "b", "c"], ["a", "x", "y"], w=1, k=3) == ["a", "x", "y"]


def test_slot_split_backfills_with_warm_when_new_items_run_out():
    assert slot_split(["a", "b", "c", "d"], [], w=0, k=3) == ["a", "b", "c"]


def test_slot_split_with_w_equal_k_is_the_warm_list():
    assert slot_split(["a", "b", "c"], ["x"], w=2, k=2) == ["a", "b"]


def test_best_new_per_family_keeps_family_order_and_skips_empty_families():
    new_members = {"f1": ["a", "b"], "f3": ["c"]}
    score = {"a": 0.1, "b": 0.9, "c": 0.5}
    assert best_new_per_family(["f3", "f2", "f1"], new_members, score) == ["c", "b"]
