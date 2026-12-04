"""Day 13: slot-splitting hybrid (main) and family-then-similarity (comparison).

W = number of slots the warm model (SASRec) fills; FashionCLIP fills 12-W with new
items. W is chosen on validation by overall Recall@12 and then run on test once.
The validation SASRec is trained WITHOUT the validation window (the saved weights
saw it, so using them to choose W would leak).

Usage: python src/eval_day13.py   writes notes/results_day13.csv,
                                  notes/results_day13_validation.csv
"""
import argparse
import json

import pandas as pd
import torch

from baselines import popularity_recs
from content import history_scores
from eval_day11 import Window, best_setting, embeddings, nn_recs
from hybrid import best_new_per_family, slot_split
from metrics import evaluate
from run_sasrec import fit
from run_tiger import DEVICE, K, MAX_ITEMS, ROOT, Catalogue
from sasrec import SASRec, build_sequences, build_vocab, recommend as sasrec_recs
from tiger import TokenTrie, encode_batch, make_model, user_token

W_GRID = (12, 11, 10, 9, 8, 6, 4, 0)
SEEDS = (0, 1, 2)


def split_all(warm, new, w):
    return {c: slot_split(warm[c], new.get(c, []), w, K) for c in warm}


def new_item_lists(win, vec, setting):
    """FashionCLIP ranking of new items; empty for customers without history."""
    recs = nn_recs(win, vec, "new only", setting["agg"], setting["last_n"], 2 * K)
    return {c: r for c, r in recs.items() if c in win.seqs}


def score_rows(recs, truth, kind):
    res = evaluate(recs, truth, K)
    for t in ("new_colour", "new_product"):
        res[t] = evaluate(recs, truth[kind == t], K)["cold"]
    return res


@torch.no_grad()
def tiger_families(win, cat, rows, model, batch_size=64):
    trie = TokenTrie(cat.tokens[rows], DEVICE)
    out = {}
    known = [c for c in win.customers if c in win.seqs]
    for start in range(0, len(known), batch_size):
        batch = known[start:start + batch_size]
        history = torch.as_tensor(encode_batch(
            [win.seqs[c] for c in batch], [user_token(c) for c in batch], cat.tokens, MAX_ITEMS),
            device=DEVICE)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            _, fam = trie.search(model, history, 50, K, K)
        for c, row in zip(batch, fam.tolist()):
            out[c] = [cat.family[cat.ids[rows[i]]] for i in row if i >= 0]
    return out


def main() -> None:
    saved = json.loads((ROOT / "notes/results_sasrec.json").read_text())
    cfg, epochs = argparse.Namespace(**saved["args"]), saved["best_epoch"]
    setting = best_setting()
    assert setting == {"modality": "both", "agg": "max", "last_n": 50}

    # --- choose W on validation ---
    val = Window("val")
    vec = embeddings(val.cat.ids, setting["modality"])
    new = new_item_lists(val, vec, setting)
    model, seqs, vocab, pop, *_ = fit(val.train, None, cfg, 0, epochs)
    warm = sasrec_recs(model, seqs, vocab, val.customers, K, pop, DEVICE)
    grid = []
    for w in W_GRID:
        res = evaluate(split_all(warm, new, w), val.truth, K)
        grid.extend({"W": w, "segment": s, **v} for s, v in res.items())
    grid = pd.DataFrame(grid)
    grid.to_csv(ROOT / "notes/results_day13_validation.csv", index=False)
    overall = grid[grid.segment == "all"].set_index("W")["recall"]
    best_w = int(overall.idxmax())
    print(grid.pivot(index="W", columns="segment", values=["recall", "ndcg"])
          .sort_index(ascending=False).round(5).to_string())
    print("chosen W:", best_w, flush=True)

    # --- test ---
    win = Window("test")
    kinds = pd.read_csv(ROOT / "data/processed/cold_types.csv", dtype={"article_id": str})
    kind = win.truth["article_id"].map(dict(zip(kinds["article_id"], kinds["kind"])))
    vec = embeddings(win.cat.ids, setting["modality"])
    new = new_item_lists(win, vec, setting)
    rows = []

    def add(method, recs, w=None):
        for seg, v in score_rows(recs, win.truth, kind).items():
            rows.append({"method": method, "W": w, "segment": seg, **v})

    vocab = build_vocab(win.train)
    seqs = build_sequences(win.train, vocab)
    sasrec = SASRec(len(vocab), cfg.max_len, cfg.dim, cfg.layers, cfg.heads, cfg.dropout)
    sasrec.load_state_dict(torch.load(ROOT / "data/processed/sasrec.pt", map_location="cpu"))
    pop14 = popularity_recs(win.train, ["_"], K, last_days=14)["_"]
    warm0 = sasrec_recs(sasrec, seqs, vocab, win.customers, K, pop14, DEVICE)

    add("sasrec (seed 0)", warm0, 12)
    add("popularity 3d", popularity_recs(win.train, win.customers, K, 3))
    for name, pool in (("fashionclip new items only", "new only"), ("fashionclip all items", "all")):
        add(name, nn_recs(win, vec, pool, setting["agg"], setting["last_n"], K),
            0 if pool == "new only" else None)

    per_seed = []
    for seed in SEEDS:
        if seed == 0:
            warm = warm0
        else:  # no saved weights for these seeds: same settings, retrained
            model, s, v, p, *_ = fit(win.train, None, cfg, seed, epochs)
            warm = sasrec_recs(model, s, v, win.customers, K, p, DEVICE)
        recs = split_all(warm, new, best_w)
        add(f"slot hybrid (seed {seed})", recs, best_w)
        per_seed.append(pd.DataFrame(score_rows(recs, win.truth, kind)).T)
    mean = sum(per_seed) / len(per_seed)
    rows.extend({"method": "slot hybrid (3-seed mean)", "W": best_w, "segment": s, **v}
                for s, v in mean.to_dict("index").items())

    # --- family-then-similarity: TIGER families, best new item per family, then SASRec ---
    new_rows = set(win.cat.ids[win.pools["new only"]])
    pool_rows = win.pools["all"]
    for version in ("text", "imgtext"):
        cat = Catalogue(version)
        new_members = {}
        for a in sorted(new_rows):
            new_members.setdefault(cat.family[a], []).append(a)
        tiger = make_model(2).to(DEVICE)
        tiger.load_state_dict(torch.load(
            ROOT / f"data/processed/tiger_{version}_L2_lr0.001_seed0.pt", map_location=DEVICE))
        tiger.eval()
        families = tiger_families(win, cat, pool_rows, tiger)
        recs, n_new = {}, []
        for c in win.customers:
            picks = []
            wanted = [a for f in families.get(c, []) for a in new_members.get(f, [])]
            if wanted:
                sims = history_scores(vec, win.seqs[c], vec[[cat.vocab[a] for a in wanted]],
                                      setting["agg"], setting["last_n"])
                picks = best_new_per_family(families[c], new_members,
                                            dict(zip(wanted, sims.tolist())))
            recs[c] = slot_split(picks + warm0[c], [], K, K)  # new picks first, then SASRec
            n_new.append(len(picks))
        add(f"family-then-similarity, {version} (seed 0)", recs)
        print(f"{version}: new items per list {sum(n_new) / len(n_new):.2f}, "
              f"lists with any {sum(n > 0 for n in n_new) / len(n_new):.1%}")

    table = pd.DataFrame(rows)
    table["W"] = table["W"].astype("Int64")
    table = table[["method", "W", "segment", "recall", "ndcg", "n_users"]]
    table.to_csv(ROOT / "notes/results_day13.csv", index=False)
    wide = table.pivot(index="method", columns="segment", values="recall")
    print((wide[["warm", "cold", "all", "new_colour", "new_product"]] * 100).round(2).to_string())
    print((table.pivot(index="method", columns="segment", values="ndcg")[["warm", "cold", "all"]]
           * 100).round(2).to_string())


if __name__ == "__main__":
    main()
