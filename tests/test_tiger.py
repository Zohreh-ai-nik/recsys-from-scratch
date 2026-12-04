import itertools

import numpy as np
import pandas as pd
import torch

from tiger import (N_USER_TOKENS, TokenTrie, build_examples, encode_batch, item_tokens,
                   launch_items, make_model, user_token)


def test_item_tokens_use_a_separate_range_per_digit_and_zero_is_padding():
    out = item_tokens(np.array([[0, 0, 0, 0], [255, 1, 2, 3]]))
    assert out.tolist() == [[1, 257, 513, 769], [256, 258, 515, 772]]


def test_examples_only_see_the_past_of_the_same_customer():
    flat, starts, targets = build_examples([[5, 6, 7], [8], [9, 10]])
    assert flat.tolist() == [5, 6, 7, 8, 9, 10]
    # (history start, target position): a first purchase is never a target
    assert list(zip(starts.tolist(), targets.tolist())) == [(0, 1), (0, 2), (4, 5)]


def test_encode_batch_left_pads_and_keeps_the_most_recent_items():
    tokens = item_tokens(np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]]))
    seqs = encode_batch([[1, 2, 3], [1]], [2000, 2001], tokens, max_items=2)
    assert seqs[0].tolist() == [2000] + tokens[2].tolist() + tokens[3].tolist()
    assert seqs[1].tolist() == [2001, 0, 0, 0, 0] + tokens[1].tolist()


def test_user_token_is_stable_and_above_the_code_tokens():
    assert user_token("abc") == user_token("abc")
    assert 1025 <= user_token("abc") < 1025 + N_USER_TOKENS


def test_wide_beam_equals_brute_force_and_returns_only_real_items():
    torch.manual_seed(0)
    codes = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 2, 0], [3, 1, 2, 0], [3, 4, 5, 0]])
    tokens = item_tokens(codes)
    trie = TokenTrie(tokens)
    model = make_model(layers=1).eval()
    history = torch.tensor(np.stack(encode_batch([[0, 2]], [1500], tokens, max_items=2)))
    items, families = trie.search(model, history, beams=10, k=5, family_k=5)

    with torch.no_grad():
        out = model(input_ids=history.repeat(5, 1), attention_mask=(history != 0).repeat(5, 1),
                    decoder_input_ids=torch.tensor(np.c_[np.zeros(5, int), tokens[:, :3]]))
        logp = out.logits.log_softmax(-1)
    scores = [sum(logp[i, j, tokens[i, j]].item() for j in range(4)) for i in range(5)]
    assert items[0].tolist() == np.argsort(scores)[::-1].tolist()
    family_scores = {tuple(codes[i, :3]): sum(logp[i, j, tokens[i, j]].item() for j in range(3))
                     for i in range(5)}
    expected = sorted(family_scores, key=family_scores.get, reverse=True)
    assert [tuple(codes[i, :3]) for i in families[0] if i >= 0] == expected  # one per family
    assert families[0, -1] == -1  # only 4 families exist


def test_launch_items_are_first_sold_inside_the_window():
    tx = pd.DataFrame({"t_dat": pd.to_datetime(["2020-01-01", "2020-01-20", "2020-01-20"]),
                       "article_id": ["old", "old", "new"]})
    assert launch_items(tx, test_days=14) == {"new"}
