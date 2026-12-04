"""Day 11: why new items collapse, and what content similarity alone can do.

  nn      FashionCLIP nearest-neighbour baseline. Settings picked on validation.
  tiger   family recall at 12/50/100 families, and accuracy of the first digit.
  oracle  given the true code prefix of a new item, does similarity ranking inside
          that group put the item in the top 12?
Nothing is trained and nothing is chosen on the test window.

Usage: python src/eval_day11.py nn | tiger | oracle
Writes notes/day11/*.csv
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

from baselines import popularity_recs
from content import history_scores, per_customer_mean, rank_in_group
from families import to_families
from metrics import evaluate
from run_tiger import DAYS, DEVICE, K, MAX_ITEMS, ROOT, Catalogue, launches
from sasrec import SASRec, build_sequences, build_vocab, recommend as sasrec_recs
from split import has_history, time_split
from tiger import TokenTrie, encode_batch, make_model, user_token

OUT = ROOT / "notes/day11"
VERSIONS, SEEDS, FAMILY_KS = ("text", "imgtext"), (0, 1, 2), (12, 50, 100)
LONG = 3000  # long enough to contain 100 different families
GRID = [(m, agg, n) for m in ("image", "text", "both") for agg in ("mean", "max")
        for n in (1, 5, 20, 50)]


def embeddings(ids: np.ndarray, modality: str) -> torch.Tensor:
    data = np.load(ROOT / "data/processed/fashionclip.npz", allow_pickle=True)
    row = {a: i for i, a in enumerate(data["article_id"])}
    order = [row[a] for a in ids]
    image, text = torch.as_tensor(data["image"][order]), torch.as_tensor(data["text"][order])
    if modality == "both":  # items without an image have a zero vector -> text only
        return torch.nn.functional.normalize(image + text, dim=1).to(DEVICE)
    return {"image": image, "text": text}[modality].to(DEVICE)


class Window:
    """One evaluation window: truth rows, histories and candidate pools."""

    def __init__(self, name: str):
        train = pd.read_parquet(ROOT / "data/processed/train.parquet")
        if name == "val":
            self.train, truth = time_split(train, DAYS)
        else:
            self.train, truth = train, pd.read_parquet(ROOT / "data/processed/test.parquet")
        launched = launches()[name]
        new = launched - set(self.train["article_id"])
        # cold by the project definition: first sale anywhere falls in this window
        self.truth = truth.assign(is_cold=truth["article_id"].isin(new))
        if name == "test":
            assert (self.truth["is_cold"] == truth["is_cold"]).all()
        self.cat = Catalogue("text")  # row numbers are the same for both versions
        self.seqs = build_sequences(self.train, self.cat.vocab)
        self.customers = truth["customer_id"].unique().tolist()
        self.pools = {
            "new only": np.array(sorted(self.cat.vocab[a] for a in new)),
            "all": np.array(sorted(self.cat.vocab[a] for a in set(self.train["article_id"]) | launched)),
        }


def nn_recs(w: Window, vectors, pool: str, agg: str, last_n: int, length: int):
    rows = w.pools[pool]
    candidates = vectors[torch.as_tensor(rows, device=DEVICE)]
    fallback = popularity_recs(w.train, ["_"], length, last_days=14)["_"]
    out = {c: fallback for c in w.customers}  # no history: same fallback as other models
    for c in w.customers:
        if c in w.seqs:
            s = history_scores(vectors, w.seqs[c], candidates, agg, last_n)
            top = s.topk(min(length, len(rows))).indices.cpu().numpy()
            out[c] = w.cat.ids[rows[top]].tolist()
    return out


def best_setting():
    return json.loads((OUT / "nn_setting.json").read_text())


def family_scores(recs, truth, family, ks=FAMILY_KS):
    """Recall when the first k different families are kept."""
    fam_truth = truth.assign(article_id=truth["article_id"].map(family))
    return {k: evaluate(to_families(recs, family, k), fam_truth, k) for k in ks}


def run_nn():
    val = Window("val")
    vectors = {m: embeddings(val.cat.ids, m) for m in ("image", "text", "both")}
    grid = []
    for m, agg, n in GRID:
        res = evaluate(nn_recs(val, vectors[m], "new only", agg, n, K), val.truth, K)["cold"]
        grid.append({"modality": m, "agg": agg, "last_n": n, **res})
        print(grid[-1], flush=True)
    pd.DataFrame(grid).to_csv(OUT / "nn_validation_grid.csv", index=False)
    best = max(grid, key=lambda r: r["ndcg"])
    setting = {k: best[k] for k in ("modality", "agg", "last_n")}
    (OUT / "nn_setting.json").write_text(json.dumps(setting))
    print("chosen on validation:", setting)

    w = Window("test")
    vec = embeddings(w.cat.ids, setting["modality"])
    cfg = json.loads((ROOT / "notes/results_sasrec.json").read_text())["args"]
    vocab = build_vocab(w.train)
    sasrec = SASRec(len(vocab), cfg["max_len"], cfg["dim"], cfg["layers"], cfg["heads"], cfg["dropout"])
    sasrec.load_state_dict(torch.load(ROOT / "data/processed/sasrec.pt", map_location="cpu"))
    pop = popularity_recs(w.train, w.customers, LONG, 14)
    models = {
        "nn, new items only": nn_recs(w, vec, "new only", setting["agg"], setting["last_n"], LONG),
        "nn, all items": nn_recs(w, vec, "all", setting["agg"], setting["last_n"], LONG),
        "popularity 14d": pop,
        "sasrec (seed 0)": sasrec_recs(sasrec, build_sequences(w.train, vocab), vocab, w.customers,
                                       LONG, pop[w.customers[0]], DEVICE),
    }
    rows = []
    for who, truth in (("all", w.truth), ("with_history", w.truth[has_history(w.truth, w.train)])):
        for name, recs in models.items():
            for seg, v in evaluate(recs, truth, K).items():
                rows.append({"model": name, "version": "-", "level": "item", "k": K,
                             "customers": who, "segment": seg, **v})
            for version in VERSIONS:
                for k, res in family_scores(recs, truth, Catalogue(version).family).items():
                    rows.extend({"model": name, "version": version, "level": "family", "k": k,
                                 "customers": who, "segment": seg, **v} for seg, v in res.items())
    pd.DataFrame(rows).to_csv(OUT / "nn_test.csv", index=False)
    new = set(w.cat.ids[w.pools["new only"]])
    print("new candidates:", len(new), "random top-12 recall about", round(K / len(new), 4))


@torch.no_grad()
def run_tiger(beams=200, batch_size=32):
    w = Window("test")
    known = [c for c in w.customers if c in w.seqs]
    truth = w.truth[w.truth["customer_id"].isin(known)]
    family_rows, digit_rows = [], []
    for version in VERSIONS:
        cat = Catalogue(version)
        rows = w.pools["all"]
        trie = TokenTrie(cat.tokens[rows], DEVICE)
        allowed = trie.tables[0][1][0]
        first = dict(zip(cat.ids, cat.tokens[:, 0].tolist()))  # article -> first token
        for seed in SEEDS:
            model = make_model(2).to(DEVICE)
            model.load_state_dict(torch.load(
                ROOT / f"data/processed/tiger_{version}_L2_lr0.001_seed{seed}.pt", map_location=DEVICE))
            model.eval()
            families, order = {}, {}
            for start in range(0, len(known), batch_size):
                batch = known[start:start + batch_size]
                history = torch.as_tensor(encode_batch(
                    [w.seqs[c] for c in batch], [user_token(c) for c in batch],
                    cat.tokens, MAX_ITEMS), device=DEVICE)
                with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                    _, fam = trie.search(model, history, beams, K, max(FAMILY_KS))
                    logits = model(input_ids=history, attention_mask=history != 0,
                                   decoder_input_ids=history.new_zeros(len(batch), 1)).logits[:, -1]
                ranked = logits.float().masked_fill(~allowed, -torch.inf).argsort(1, descending=True)
                for c, f, d in zip(batch, fam.tolist(), ranked[:, :int(allowed.sum())].tolist()):
                    families[c] = [cat.family[cat.ids[rows[i]]] for i in f if i >= 0]
                    order[c] = {token: rank for rank, token in enumerate(d, start=1)}
            fam_truth = truth.assign(article_id=truth["article_id"].map(cat.family))
            for k in FAMILY_KS:
                for seg, v in evaluate(families, fam_truth, k).items():
                    family_rows.append({"version": version, "seed": seed, "k": k, "segment": seg, **v})
            for seg, part in (("warm", truth[~truth["is_cold"]]), ("cold", truth[truth["is_cold"]])):
                pairs = part[["customer_id", "article_id"]].drop_duplicates()
                ranks = [order[c][first[a]] for c, a in pairs.itertuples(index=False)]
                for k in (1, 12, 50):
                    digit_rows.append({"model": "tiger", "version": version, "seed": seed, "k": k,
                                       "segment": seg, "recall": per_customer_mean(
                                           pairs["customer_id"].tolist(), [r <= k for r in ranks])})
            print(version, seed, "done", flush=True)
        # references for the first digit: recent popularity, and the customer's own history
        recent = w.train[w.train["t_dat"] > w.train["t_dat"].max() - pd.Timedelta(days=14)]
        popular = recent["article_id"].map(first).value_counts().index.tolist()
        own = {c: list(dict.fromkeys(first[cat.ids[i]] for i in reversed(w.seqs[c]))) for c in known}
        for name, ranked_for in (("popular digits", lambda c: popular),
                                 ("own recent digits", lambda c: own[c])):
            for seg, part in (("warm", truth[~truth["is_cold"]]), ("cold", truth[truth["is_cold"]])):
                pairs = part[["customer_id", "article_id"]].drop_duplicates()
                for k in (1, 12, 50):
                    hits = [first[a] in ranked_for(c)[:k] for c, a in pairs.itertuples(index=False)]
                    digit_rows.append({"model": name, "version": version, "seed": 0, "k": k,
                                       "segment": seg,
                                       "recall": per_customer_mean(pairs["customer_id"].tolist(), hits)})
    pd.DataFrame(family_rows).to_csv(OUT / "tiger_families.csv", index=False)
    pd.DataFrame(digit_rows).to_csv(OUT / "first_digit.csv", index=False)


def run_oracle():
    w = Window("test")
    setting = best_setting()
    vectors = embeddings(w.cat.ids, setting["modality"])
    pairs = w.truth[w.truth["is_cold"] & w.truth["customer_id"].isin(w.seqs.keys())]
    pairs = pairs[["customer_id", "article_id"]].drop_duplicates()
    scores = {}  # customer -> similarity to every article
    for c in pairs["customer_id"].unique():
        scores[c] = history_scores(vectors, w.seqs[c], vectors, setting["agg"], setting["last_n"])
    rows = []
    for version in VERSIONS:
        tokens = Catalogue(version).tokens
        for digits in (1, 2, 3):
            for pool, members in w.pools.items():
                groups = {}
                for r in members:
                    groups.setdefault(tuple(tokens[r, :digits]), []).append(r)
                groups = {k: np.array(v) for k, v in groups.items()}
                hit, chance, size = [], [], []
                for c, a in pairs.itertuples(index=False):
                    target = w.cat.vocab[a]
                    group = groups[tuple(tokens[target, :digits])]
                    hit.append(rank_in_group(scores[c], group, target) <= K)
                    chance.append(min(1.0, K / len(group)))
                    size.append(len(group))
                who = pairs["customer_id"].tolist()
                rows.append({"version": version, "digits_given": digits, "pool": pool,
                             "similarity_recall": per_customer_mean(who, hit),
                             "random_recall": per_customer_mean(who, chance),
                             "median_group_size": float(np.median(size)),
                             "share_group_le_12": float(np.mean(np.array(size) <= K)),
                             "n_users": len(set(who))})
    pd.DataFrame(rows).to_csv(OUT / "oracle.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"nn": run_nn, "tiger": run_tiger, "oracle": run_oracle}[sys.argv[1]]()
