"""Local demo: one customer's history and what each method would recommend.

Uses saved weights and the TEST window; nothing is trained or tuned here. The
slider is for looking at the trade-off, not for choosing a setting.
Runs on this machine only (the H&M data may not be redistributed).

Usage: python src/demo.py       then open http://127.0.0.1:7860
"""
import json
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import numpy as np
import pandas as pd
import torch

from baselines import popularity_recs
from content import history_scores
from eval_day11 import Window, best_setting, embeddings
from hybrid import slot_split
from run_tiger import DEVICE, K, MAX_ITEMS, ROOT, Catalogue, recommend as tiger_recs
from sasrec import SASRec, build_sequences, build_vocab, recommend as sasrec_recs

IMAGES = ROOT / "data/h-and-m-personalized-fashion-recommendations/images"
PER_GROUP, HISTORY_SHOWN = 40, 12


class Demo:
    def __init__(self):
        self.win = Window("test")
        self.setting = best_setting()
        self.vec = embeddings(self.win.cat.ids, self.setting["modality"])
        self.new_rows = self.win.pools["new only"]
        self.new_ids = set(self.win.cat.ids[self.new_rows])
        names = pd.read_csv(ROOT / "data/raw/articles.csv", dtype={"article_id": str},
                            usecols=["article_id", "prod_name", "colour_group_name"])
        self.names = {a: f"{n}, {c}" for a, n, c in names.itertuples(index=False)}

        cfg = json.loads((ROOT / "notes/results_sasrec.json").read_text())["args"]
        self.vocab = build_vocab(self.win.train)
        self.seqs = build_sequences(self.win.train, self.vocab)
        self.sasrec = SASRec(len(self.vocab), cfg["max_len"], cfg["dim"], cfg["layers"],
                             cfg["heads"], cfg["dropout"])
        self.sasrec.load_state_dict(torch.load(ROOT / "data/processed/sasrec.pt", map_location="cpu"))
        self.popular = popularity_recs(self.win.train, ["_"], K, last_days=14)["_"]

        from tiger import make_model
        self.cat = Catalogue("imgtext")
        self.tiger = make_model(2).to(DEVICE)
        self.tiger.load_state_dict(torch.load(
            ROOT / "data/processed/tiger_imgtext_L2_lr0.001_seed0.pt", map_location=DEVICE))
        self.candidates = set(self.cat.ids[self.win.pools["all"]])

        truth = self.win.truth
        self.bought = truth.groupby("customer_id")["article_id"].apply(lambda s: list(dict.fromkeys(s)))
        with_history = [c for c in self.bought.index if c in self.win.seqs]
        buyers_of_new = set(truth[truth["is_cold"]]["customer_id"])
        rng = np.random.default_rng(0)
        self.choices = {}  # label -> customer id (ids are never shown)
        for label, group in (("bought a new item", [c for c in with_history if c in buyers_of_new]),
                             ("older items only", [c for c in with_history if c not in buyers_of_new])):
            for i, c in enumerate(rng.choice(group, PER_GROUP, replace=False), start=1):
                self.choices[f"Customer {i} ({label})"] = str(c)

    def gallery(self, items, bought=()):
        out = []
        for a in items:
            path = IMAGES / a[:3] / f"{a}.jpg"
            if not path.exists():
                continue
            tags = ("NEW · " if a in self.new_ids else "") + ("BOUGHT · " if a in bought else "")
            out.append((str(path), tags + self.names.get(a, a)))
        return out

    def show(self, label, new_slots):
        c = self.choices[label]
        new_slots = int(new_slots)
        bought = self.bought[c]
        history = [self.win.cat.ids[i] for i in self.win.seqs[c]][::-1][:HISTORY_SHOWN]

        warm = sasrec_recs(self.sasrec, self.seqs, self.vocab, [c], K, self.popular, DEVICE)[c]
        scores = history_scores(self.vec, self.win.seqs[c],
                                self.vec[torch.as_tensor(self.new_rows, device=DEVICE)],
                                self.setting["agg"], self.setting["last_n"])
        new = self.win.cat.ids[self.new_rows[scores.topk(2 * K).indices.cpu().numpy()]].tolist()
        tiger = tiger_recs(self.tiger, self.cat, {c: self.win.seqs[c]}, [c], self.candidates,
                           self.popular, 50)[0][c]
        mixed = slot_split(warm, new, K - new_slots, K)

        found = lambda recs: len(set(recs) & set(bought))
        summary = (f"**Items bought in the test window that appear in the list** (of {len(bought)}): "
                   f"SASRec {found(warm)}, TIGER {found(tiger)}, mix {found(mixed)}, "
                   f"new items only {found(new[:K])}")
        return (self.gallery(history), self.gallery(bought), summary, self.gallery(warm, bought),
                self.gallery(tiger, bought), self.gallery(mixed, bought),
                self.gallery(new[:K], bought))


def build():
    d = Demo()
    with gr.Blocks(title="Cold-start fashion recommendation") as app:
        gr.Markdown("# New items in fashion recommendation (H&M)\n"
                    "**NEW** = never sold before the test window. **BOUGHT** = the customer really "
                    "bought it in that window. One customer is an illustration, not a result.")
        with gr.Row():
            who = gr.Dropdown(list(d.choices), value=list(d.choices)[0], label="Customer")
            slots = gr.Slider(0, K, value=2, step=1, label="Slots given to new items (mix)")
        grid = dict(columns=6, height="auto", object_fit="contain")
        history = gr.Gallery(label="Recent purchases (newest first)", **grid)
        bought = gr.Gallery(label="What they bought in the test window", **grid)
        summary = gr.Markdown()
        warm = gr.Gallery(label="SASRec", **grid)
        tiger = gr.Gallery(label="TIGER (image+text Semantic IDs)", **grid)
        mixed = gr.Gallery(label="Mix: SASRec + FashionCLIP new items", **grid)
        new = gr.Gallery(label="FashionCLIP, new items only", **grid)
        outputs = [history, bought, summary, warm, tiger, mixed, new]
        for event in (who.change, slots.release, app.load):
            event(d.show, [who, slots], outputs)
    return app


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", allowed_paths=[str(IMAGES)])
