"""Train and evaluate TIGER on the text and image+text Semantic IDs.

Same split as SASRec: the last 14 days of train are validation (epochs and model
size are chosen there); then retrain on all of train and evaluate test once.

Candidates that can be generated: articles bought in the (sampled) training data
plus articles launching in the evaluated window (first sale anywhere in it), whose
photo and text are assumed known.

Usage:
  python src/run_tiger.py --stage val  --version text --layers 4
  python src/run_tiger.py --stage test --version text --seed 0
Finished runs are saved in notes/tiger/ and skipped when run again.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import popularity_recs
from metrics import evaluate
from sasrec import build_sequences
from split import label_cold, time_split
from tiger import (TokenTrie, build_examples, encode_batch, history_tokens, item_tokens,
                   launch_items, make_model, user_token)

K, DAYS, MAX_ITEMS = 12, 14, 20
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notes/tiger"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def launches() -> dict[str, set[str]]:
    """Launch items of the validation and test windows, from the FULL transactions."""
    path = ROOT / "data/processed/launch_items.csv"
    if not path.exists():
        tx = pd.read_csv(ROOT / "data/raw/transactions_train.csv", usecols=["t_dat", "article_id"],
                         dtype={"article_id": str}, parse_dates=["t_dat"])
        parts = {"test": launch_items(tx, DAYS), "val": launch_items(time_split(tx, DAYS)[0], DAYS)}
        pd.DataFrame([(w, a) for w, s in parts.items() for a in sorted(s)],
                     columns=["window", "article_id"]).to_csv(path, index=False)
    saved = pd.read_csv(path, dtype={"article_id": str})
    return {w: set(g["article_id"]) for w, g in saved.groupby("window")}


class Catalogue:
    def __init__(self, version: str):
        table = pd.read_parquet(ROOT / "data/processed/semantic_ids.parquet")
        self.ids = table["article_id"].to_numpy()
        codes = table[[f"{version}_c{i}" for i in (1, 2, 3, 4)]].to_numpy()
        self.vocab = {a: i for i, a in enumerate(self.ids)}
        self.tokens = item_tokens(codes)
        self.family = dict(zip(self.ids, [f"{a}-{b}-{c}" for a, b, c in codes[:, :3]]))


def recommend(model, cat, seqs, customers, candidates, fallback, beams, batch_size=64):
    """Top-12 articles and top-12 families (one member article each) per customer."""
    model.eval()
    rows = np.array(sorted(cat.vocab[a] for a in candidates))
    trie = TokenTrie(cat.tokens[rows], DEVICE)
    fallback_families = list(dict.fromkeys(cat.family[a] for a in fallback))[:K]
    items = {c: fallback[:K] for c in customers}
    families = {c: fallback_families for c in customers}
    known = [c for c in customers if c in seqs]
    for start in range(0, len(known), batch_size):
        batch = known[start:start + batch_size]
        history = encode_batch([seqs[c] for c in batch], [user_token(c) for c in batch],
                               cat.tokens, MAX_ITEMS)
        with torch.autocast(DEVICE):
            got, fam = trie.search(model, torch.as_tensor(history, device=DEVICE), beams, K, K)
        for c, i_row, f_row in zip(batch, got.tolist(), fam.tolist()):
            items[c] = [cat.ids[rows[i]] for i in i_row if i >= 0]
            families[c] = [cat.family[cat.ids[rows[i]]] for i in f_row if i >= 0]
    return items, families


def score(items, families, truth, cat):
    """Item level, and family level (right 3-digit family among the top 12)."""
    as_family = truth.assign(article_id=truth["article_id"].map(cat.family))
    return {"item": evaluate(items, truth, K), "family": evaluate(families, as_family, K)}


def fit(cat, train, a, epochs, eval_df=None, candidates=None):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    seqs = build_sequences(train, cat.vocab)  # article_id -> catalogue row
    names = list(seqs)
    flat, starts, targets = build_examples([seqs[c] for c in names])
    lengths = [len(seqs[c]) for c in names]
    users = np.repeat([user_token(c) for c in names], lengths)
    pop = popularity_recs(train, ["_"], K, last_days=14)["_"]
    model = make_model(a.layers).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(targets) / a.batch_size)
    # warm up, then inverse square-root decay (as in the paper, with a smaller peak)
    warmup = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, math.sqrt(warmup / (s + 1))))
    scaler = torch.amp.GradScaler(DEVICE)
    best, history = {"ndcg": -1.0, "epoch": 0}, []
    bad = 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        order = rng.permutation(len(targets))
        for s in range(0, len(order), a.batch_size):
            pick = order[s:s + a.batch_size]
            end = targets[pick]
            enc = torch.as_tensor(history_tokens(flat, starts[pick], end, users[end],
                                                 cat.tokens, MAX_ITEMS), device=DEVICE)
            labels = torch.as_tensor(cat.tokens[flat[end]], device=DEVICE)
            with torch.autocast(DEVICE):
                loss = model(input_ids=enc, attention_mask=enc != 0, labels=labels).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(pick)
        line = f"epoch {epoch:3d} loss {total / len(order):.3f} ({time.time() - t0:.0f}s)"
        if eval_df is not None and epoch % a.every == 0:
            customers = eval_df["customer_id"].unique().tolist()
            res = score(*recommend(model, cat, seqs, customers, candidates, pop, a.beams),
                        eval_df, cat)
            warm = res["item"]["warm"]
            history.append({"epoch": epoch, "loss": total / len(order), **res})
            line += (f" val warm item recall {warm['recall']:.4f} ndcg {warm['ndcg']:.4f}"
                     f" | warm family recall {res['family']['warm']['recall']:.4f}"
                     f" (total {time.time() - t0:.0f}s)")
            if warm["ndcg"] > best["ndcg"]:
                best, bad = {"ndcg": warm["ndcg"], "recall": warm["recall"], "epoch": epoch}, 0
            else:
                bad += 1
        print(line, flush=True)
        if bad >= a.patience:
            break
    return model, seqs, pop, best, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["val", "test"], required=True)
    p.add_argument("--version", choices=["text", "imgtext"], required=True)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--beams", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--every", type=int, default=3)
    p.add_argument("--patience", type=int, default=3, help="checks without improvement")
    p.add_argument("--history", type=int, default=MAX_ITEMS, help="past items the model sees")
    p.add_argument("--epochs", type=int, help="test stage: default = best epoch on validation")
    a = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{a.version}_L{a.layers}_lr{a.lr:g}"
    if a.history != MAX_ITEMS:
        tag += f"_h{a.history}"
    globals()["MAX_ITEMS"] = a.history  # used by fit() and recommend()
    out = OUT / (f"val_{tag}.json" if a.stage == "val" else f"test_{tag}_seed{a.seed}.json")
    if out.exists():
        print(f"{out.name} exists, skipping")
        return
    cat = Catalogue(a.version)
    train = pd.read_parquet(ROOT / "data/processed/train.parquet")

    if a.stage == "val":
        fit_part, val = time_split(train, DAYS)
        val = val.assign(is_cold=label_cold(val, fit_part))
        candidates = set(fit_part["article_id"]) | launches()["val"]
        *_, best, history = fit(cat, fit_part, a, a.max_epochs, val, candidates)
        out.write_text(json.dumps({"args": vars(a), "best": best, "history": history}, indent=1))
        print("best", best)
        return

    epochs = a.epochs or json.loads((OUT / f"val_{tag}.json").read_text())["best"]["epoch"]
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    candidates = set(train["article_id"]) | launches()["test"]
    model, seqs, pop, *_ = fit(cat, train, a, epochs)
    torch.save(model.state_dict(), ROOT / f"data/processed/tiger_{tag}_seed{a.seed}.pt")
    customers = test["customer_id"].unique().tolist()
    items, families = recommend(model, cat, seqs, customers, candidates, pop, a.beams)
    res = score(items, families, test, cat)
    res["with_history"] = score(items, families, test[test["customer_id"].isin(seqs.keys())], cat)
    out.write_text(json.dumps({"args": vars(a), "epochs": epochs,
                               "n_candidates": len(candidates), "result": res}, indent=1))
    print(json.dumps({k: res[k] for k in ("item", "family")}))


if __name__ == "__main__":
    main()
