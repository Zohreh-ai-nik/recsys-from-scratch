import pandas as pd
import torch

from sasrec import SASRec, build_sequences, build_vocab, pad_batch, recommend


def _train():
    return pd.DataFrame(
        {
            "t_dat": pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-02", "2020-01-01"]),
            "customer_id": ["a", "a", "a", "b"],
            "article_id": ["z", "x", "y", "y"],
        }
    )


def test_vocab_reserves_zero_for_padding():
    vocab = build_vocab(_train())
    assert vocab == {"x": 1, "y": 2, "z": 3}


def test_sequences_are_ordered_by_date():
    t = _train()
    assert build_sequences(t, build_vocab(t)) == {"a": [1, 2, 3], "b": [2]}


def test_pad_batch_left_pads_and_keeps_most_recent():
    out = pad_batch([[1, 2, 3], [4]], max_len=2)
    assert out.tolist() == [[2, 3], [0, 4]]


def test_model_is_causal():
    """Changing a later item must not change earlier positions."""
    torch.manual_seed(0)
    m = SASRec(n_items=10, max_len=4, dim=8, n_layers=2, n_heads=2, dropout=0.0).eval()
    a = m(torch.tensor([[1, 2, 3, 4]]))
    b = m(torch.tensor([[1, 2, 3, 9]]))
    assert torch.allclose(a[:, :3], b[:, :3])
    assert not torch.allclose(a[:, 3], b[:, 3])


def test_padding_gives_finite_outputs():
    m = SASRec(n_items=10, max_len=4, dim=8, n_layers=2, n_heads=2, dropout=0.0).eval()
    assert torch.isfinite(m(torch.tensor([[0, 0, 0, 4]]))).all()


def test_recommend_never_returns_padding_and_falls_back_without_history():
    m = SASRec(n_items=3, max_len=4, dim=8, n_layers=1, n_heads=1, dropout=0.0)
    vocab = {"x": 1, "y": 2, "z": 3}
    recs = recommend(m, {"a": [1, 2]}, vocab, ["a", "new"], k=3, fallback=["y"], device="cpu")
    assert sorted(recs["a"]) == ["x", "y", "z"]
    assert recs["new"] == ["y"]
