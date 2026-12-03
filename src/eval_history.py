"""Every model's test metrics for all customers and for customers with history only.

Customers without history stay in the main numbers and get a popularity list.
SASRec is retrained with the settings already chosen on validation.

Usage: python src/eval_history.py
"""
import argparse
import json

import pandas as pd

from baselines import item_similarity_recs, popularity_recs
from metrics import evaluate
from run_sasrec import DEVICE, K, ROOT, fit
from sasrec import recommend
from split import has_history


def main() -> None:
    saved = json.loads((ROOT / "notes/results_sasrec.json").read_text())
    args = argparse.Namespace(**saved["args"])
    train = pd.read_parquet(ROOT / "data/processed/train.parquet")
    test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    customers = test["customer_id"].unique().tolist()
    subsets = {"all customers": test, "with history": test[has_history(test, train)]}
    print("customers:", {k: v["customer_id"].nunique() for k, v in subsets.items()})

    models = {f"popularity {d or 'all time'}": popularity_recs(train, customers, K, d)
              for d in (3, 7, 14, 28, None)}
    models["item-similarity"] = item_similarity_recs(train, customers, K)
    for seed in args.seeds:
        model, seqs, vocab, pop, *_ = fit(train, None, args, seed, saved["best_epoch"])
        models[f"sasrec seed {seed}"] = recommend(model, seqs, vocab, customers, K, pop, DEVICE)

    rows = [{"model": m, "customers": s, "segment": seg, **res}
            for m, recs in models.items() for s, part in subsets.items()
            for seg, res in evaluate(recs, part, K).items()]
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "notes/results_history.csv", index=False)
    table["model"] = table["model"].str.replace(r" seed \d", " (3 seeds)", regex=True)
    mean = table[table.segment == "warm"].groupby(["model", "customers"])[["recall", "ndcg"]].mean()
    print("WARM\n" + mean.round(4).to_string())


if __name__ == "__main__":
    main()
