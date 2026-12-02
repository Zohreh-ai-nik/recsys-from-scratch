"""Train and evaluate SASRec.

1. Hold out the last 14 days of TRAIN as validation. Pick the number of epochs
   and the popularity window there.
2. Retrain on all of train for that many epochs.
3. Evaluate once on test.

Usage (from the repo root): python src/run_sasrec.py
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from baselines import popularity_recs
from metrics import evaluate
from sasrec import SASRec, build_sequences, build_vocab, recommend, train_epoch
from split import label_cold, time_split

K = 12
VAL_DAYS = 14
ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fit(train, eval_df, a, seed, epochs, log=True):
    """Train for up to `epochs`. If eval_df is given, score it every `a.every`
    epochs and stop after `a.patience` checks without a better warm NDCG."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    vocab = build_vocab(train)
    seqs = build_sequences(train, vocab)
    model = SASRec(len(vocab), a.max_len, a.dim, a.layers, a.heads, a.dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    pop = popularity_recs(train, ["_"], K, last_days=14)["_"]
    best, best_epoch, bad, history = -1.0, 0, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss = train_epoch(model, list(seqs.values()), opt, scaler, a.batch_size, DEVICE, gen)
        if eval_df is not None and epoch % a.every == 0:
            customers = eval_df["customer_id"].unique().tolist()
            res = evaluate(recommend(model, seqs, vocab, customers, K, pop, DEVICE), eval_df, K)
            history.append({"epoch": epoch, "loss": loss, **res["warm"]})
            if log:
                print(f"epoch {epoch:3d} loss {loss:.3f} val warm recall {res['warm']['recall']:.4f} "
                      f"ndcg {res['warm']['ndcg']:.4f} ({time.time() - t0:.0f}s/epoch)", flush=True)
            if res["warm"]["ndcg"] > best:
                best, best_epoch, bad = res["warm"]["ndcg"], epoch, 0
            else:
                bad += 1
                if bad >= a.patience:
                    break
    return model, seqs, vocab, pop, best_epoch, best, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-len", type=int, default=50)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=3e-3)  # chosen on validation
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--val-only", action="store_true", help="tune: never touches test")
    a = p.parse_args()

    train = pd.read_parquet(ROOT / "data/processed/train.parquet")
    fit_part, val = time_split(train, VAL_DAYS)
    val = val.assign(is_cold=label_cold(val, fit_part))

    *_, best_epoch, best, history = fit(fit_part, val, a, a.seeds[0], a.max_epochs)
    print(f"best epoch {best_epoch}, val warm ndcg {best:.4f}")
    if a.val_only:
        return

    val_users = val["customer_id"].unique().tolist()
    windows = {}
    for days in (3, 7, 14, 28, None):
        res = evaluate(popularity_recs(fit_part, val_users, K, days), val, K)
        windows[str(days)] = res["warm"]
        print(f"popularity window {days}: val warm {res['warm']}")

    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    customers = test["customer_id"].unique().tolist()
    runs = []
    for seed in a.seeds:
        model, seqs, vocab, pop, *_ = fit(train, None, a, seed, best_epoch)
        res = evaluate(recommend(model, seqs, vocab, customers, K, pop, DEVICE), test, K)
        runs.append(res)
        print(f"seed {seed} TEST {res}", flush=True)
        if seed == a.seeds[0]:
            torch.save(model.state_dict(), ROOT / "data/processed/sasrec.pt")
            no_hist = [c for c in customers if c not in seqs]
            with_hist = test[test["customer_id"].isin(seqs.keys())]
            extra = {"n_test_customers": len(customers), "n_no_history": len(no_hist),
                     "with_history": evaluate(recommend(model, seqs, vocab, customers, K, pop, DEVICE),
                                              with_hist, K)}
            print(extra)

    for seg in ("all", "warm", "cold"):
        for metric in ("recall", "ndcg"):
            values = pd.Series([r[seg][metric] for r in runs])
            print(f"SASRec {seg:4s} {metric:6s} mean {values.mean():.4f} std {values.std():.4f}")
    (ROOT / "notes/results_sasrec.json").write_text(json.dumps(
        {"args": vars(a), "best_epoch": best_epoch, "val_history": history,
         "popularity_val": windows, "test_runs": runs, **extra}, indent=2))


if __name__ == "__main__":
    main()
