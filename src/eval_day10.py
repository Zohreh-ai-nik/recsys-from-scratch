"""Day 9-10 comparison: TIGER (saved weights) and the baselines on the same test split.

Item level: top 12 articles. Family level: top 12 different 3-digit codes, per
Semantic ID version; baselines get a long ranked list mapped to families.
Also splits cold into new colour / new product, and counts how often TIGER puts
any cold item in its list. Nothing is trained or tuned here.

Usage: python src/eval_day10.py
Writes notes/results_tiger.csv (one row per run) and notes/tiger/cold_exposure.csv.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from baselines import item_similarity_recs, popularity_recs
from families import to_families
from metrics import evaluate
from run_tiger import DEVICE, K, OUT, ROOT, Catalogue, launches, recommend as tiger_recs
from sasrec import SASRec, build_sequences, build_vocab, recommend as sasrec_recs
from split import has_history
from tiger import make_model

LONG = 500  # ranked list long enough to contain 12 different families
VERSIONS = ("text", "imgtext")
SEEDS = (0, 1, 2)


def main() -> None:
    train = pd.read_parquet(ROOT / "data/processed/train.parquet")
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    kinds = pd.read_csv(ROOT / "data/processed/cold_types.csv", dtype={"article_id": str})
    kind = test["article_id"].map(dict(zip(kinds["article_id"], kinds["kind"])))
    assert kind.notna().all()
    customers = test["customer_id"].unique().tolist()
    rows, exposure = [], []

    def add(model, version, level, seed, recs, truth):
        """truth: test rows whose article_id matches what recs contains."""
        for who, mask in (("all", np.ones(len(truth), bool)),
                          ("with_history", has_history(test, train).to_numpy())):
            part = truth[mask]
            res = evaluate(recs, part, K)
            for t in ("new_colour", "new_product"):
                res[t] = evaluate(recs, part[(kind[mask] == t).to_numpy()], K)["cold"]
            rows.extend({"model": model, "version": version, "level": level, "seed": seed,
                         "customers": who, "segment": seg, **v} for seg, v in res.items())

    # --- baselines: one long ranked list each ---
    cfg = argparse.Namespace(**json.loads((ROOT / "notes/results_sasrec.json").read_text())["args"])
    vocab = build_vocab(train)
    seqs = build_sequences(train, vocab)
    sasrec = SASRec(len(vocab), cfg.max_len, cfg.dim, cfg.layers, cfg.heads, cfg.dropout)
    sasrec.load_state_dict(torch.load(ROOT / "data/processed/sasrec.pt", map_location="cpu"))
    pop_long = popularity_recs(train, ["_"], LONG, last_days=14)["_"]
    baselines = {
        "popularity 3d": popularity_recs(train, customers, LONG, 3),
        "popularity 14d": popularity_recs(train, customers, LONG, 14),
        "item-similarity": item_similarity_recs(train, customers, LONG),
        "sasrec (saved seed 0)": sasrec_recs(sasrec, seqs, vocab, customers, LONG, pop_long, DEVICE),
    }
    for name, recs in baselines.items():
        add(name, "-", "item", 0, recs, test)
        for version in VERSIONS:
            family = Catalogue(version).family
            add(name, version, "family", 0, to_families(recs, family, K),
                test.assign(article_id=test["article_id"].map(family)))

    # --- TIGER from saved weights ---
    cold_items = launches()["test"] - set(train["article_id"])
    candidates = set(train["article_id"]) | launches()["test"]
    for version in VERSIONS:
        cat = Catalogue(version)
        tseqs = build_sequences(train, cat.vocab)
        pop = popularity_recs(train, ["_"], K, last_days=14)["_"]
        truth_family = test.assign(article_id=test["article_id"].map(cat.family))
        for seed in SEEDS:
            tag = f"{version}_L2_lr0.001_seed{seed}"
            model = make_model(2).to(DEVICE)
            model.load_state_dict(torch.load(ROOT / f"data/processed/tiger_{tag}.pt"))
            items, families = tiger_recs(model, cat, tseqs, customers, candidates, pop, 50)
            add("tiger", version, "item", seed, items, test)
            add("tiger", version, "family", seed, families, truth_family)
            # the same numbers as the run that saved these weights
            saved = json.loads((OUT / f"test_{tag}.json").read_text())["result"]
            now = evaluate(items, test, K)["warm"]["recall"]
            print(tag, "warm item recall saved", round(saved["item"]["warm"]["recall"], 5),
                  "recomputed", round(now, 5), flush=True)
            lists = [items[c] for c in customers if c in tseqs]
            exposure.append({
                "version": version, "seed": seed,
                "cold_share_of_slots": sum(a in cold_items for l in lists for a in l)
                / sum(map(len, lists)),
                "users_with_any_cold": np.mean([any(a in cold_items for a in l) for l in lists]),
                "cold_share_of_candidates": len(cold_items) / len(candidates),
            })

    pd.DataFrame(rows).to_csv(ROOT / "notes/results_tiger.csv", index=False)
    pd.DataFrame(exposure).to_csv(OUT / "cold_exposure.csv", index=False)
    print(pd.DataFrame(exposure).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
