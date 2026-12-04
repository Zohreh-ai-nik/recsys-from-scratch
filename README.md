# Cold-start in generative fashion recommendation (H&M)

Can image + text information stop **new items** from disappearing in a generative recommender?

**Short answer, in this setup: not through the Semantic IDs alone.** A small TIGER never hit a new
item exactly, with text codes or with image+text codes. Plain FashionCLIP similarity can find new
items, but every slot given to them cost more accuracy on older items than it gained.

- TIGER put new items in 0.04-0.09% of its slots, although they were 2.2% of its candidates.
- FashionCLIP similarity over new items only reached 4.12% Recall@12 on new items (random: about
  0.8%).
- TIGER's guess at the first digit of a new item's code was no better than guessing popular digits.
- These results are for a small, lightly tuned TIGER. They do not show that
  generative recommenders in general must fail this way.

## Setup of the experiment

- Data: [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations),
  50,000 sampled customers.
- Time split: test is the last 14 days (2020-09-09 to 2020-09-22). No later data in training.
- **Cold item:** never sold to any customer in the full training period.
- Metrics: Recall@12 and NDCG@12, reported separately for warm and cold items.
- Settings are chosen on a validation window (the last 14 days of train). The exception is the
  list of popularity windows below, all shown on test; the main baseline (3 days) was picked on
  validation.
- Assumption: on the prediction date, photos and descriptions of items launching in the test
  period are already known, but none of their sales are.

## Results

Test set: 4,840 customers (4,732 with a warm purchase, 956 with a cold purchase).

| Model | Warm Recall@12 | Warm NDCG@12 | Cold Recall@12 | Overall Recall@12 |
|---|---|---|---|---|
| SASRec (3 seeds) | **2.97%** | **2.26%** | 0 | **2.82%** |
| TIGER, text codes (3 seeds) | 2.44% | 2.01% | 0 | 2.32% |
| TIGER, image+text codes (3 seeds) | 2.44% | 2.01% | 0 | 2.32% |
| TIGER families + similarity, text (1 seed) | 2.55% | 1.28% | 0.94% | 2.51% |
| TIGER families + similarity, image+text (1 seed) | 2.67% | 1.38% | 0.69% | 2.60% |
| FashionCLIP nearest neighbours, all items | 2.11% | 1.30% | 0.05% | 1.99% |
| FashionCLIP nearest neighbours, new items only | 0.12% | 0.07% | **4.12%** | 0.41% |
| Popularity, last 3 days (main baseline) | 2.19% | 1.25% | 0 | 2.05% |
| Popularity, last 14 days | 2.14% | 1.38% | 0 | 2.04% |
| Item co-purchase similarity | 1.36% | 0.79% | 0 | 1.30% |

Seed-to-seed standard deviation of warm Recall@12: SASRec 0.17, TIGER 0.05-0.08 (percentage
points). It does not cover the choice of customer sample.

SASRec, popularity and co-purchase models can only recommend items seen in training, so their cold
score is zero by construction. "New items only" gives every slot to new items: a bar for cold
ranking, not a usable recommender.

### Hybrids

**Slot splitting:** SASRec fills the first slots and FashionCLIP fills the rest with new items. The
split was chosen on validation by overall Recall@12, which picked no new-item slots:

| Slots for new items (validation) | 0 | 1 | 2 | 3 | 4 | 6 | 12 |
|---|---|---|---|---|---|---|---|
| Overall Recall@12 | **2.65%** | 2.59% | 2.57% | 2.47% | 2.47% | 2.24% | 0.42% |
| Cold Recall@12 | 0 | 1.24% | 1.90% | 2.53% | 3.28% | 3.76% | 6.04% |

**Families + similarity:** TIGER generates 12 families, the most similar new item of each is placed
first, and SASRec fills the rest (test, seed 0; in the table above).

### Family level (first 3 digits of the Semantic ID)

Is the right family among 12 recommended families? Families differ between the two code versions,
so compare within a column only. These numbers are not comparable with the item table above.

| Model | Warm, text | Cold, text | Warm, image+text | Cold, image+text |
|---|---|---|---|---|
| TIGER (3 seeds) | 4.60% | 1.37% | 4.10% | 1.24% |
| SASRec (seed 0) | 3.89% | 0.24% | 3.76% | 0.85% |
| Popularity, last 14 days | 3.01% | 0.00% | 3.02% | 1.22% |
| Popularity, last 3 days | 3.26% | 0.05% | 2.42% | 0.00% |
| Item co-purchase similarity | 1.91% | 0.10% | 1.83% | 0.42% |

(Recall@12. A baseline scores on cold items here when it recommends an older item of the same
family.)

### The cold items

| Test items | Items | Purchase rows (sampled customers) |
|---|---|---|
| Warm | 5,815 | 17,361 |
| Cold: new colour of an existing product | 225 | 731 |
| Cold: completely new product | 293 | 956 |

### FashionCLIP embeddings

105,542 articles embedded (image and text); 442 have no image, and all 518 cold test items have
one. Sanity check: 73% of an item's 10 nearest image neighbours share its product type
(chance 5%). This shows the vectors are sensible, not yet that they help recommendation.

## Limitations

- A sample of customers, and light tuning of SASRec (five settings, one seed each).
- TIGER is smaller than in the paper. A later validation-only check (text codes, one seed) found
  that learning rate 0.003 with 50 past items raised warm Recall@12 from 2.39% to 2.71% (SASRec:
  3.04%), still rising when training stopped. The test results above use the earlier setting
  (0.001, 20 items), so they likely understate TIGER on older items; the effect on new items was
  not tested.
- Which items count as launching in the test window is taken from what sold in it. This does not
  reveal who bought them, but a live system would need a launch list.
- The test window was evaluated several times over the project. Settings were chosen on
  validation, but test diagnostics did shape which experiments came next.
- Purchases have dates but no times, so the order within a day is arbitrary.
- 411 test customers have no training history and receive popular items.

## Reproduce

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements-torch.txt   # GPU build for CUDA 13.0
uv pip install -r requirements.txt
# put the competition CSVs in data/raw/, and its images/ folder in
# data/h-and-m-personalized-fashion-recommendations/
python src/make_dataset.py
python src/run_baselines.py
python src/run_sasrec.py
python src/label_cold_types.py
python src/embed_items.py
python src/check_embeddings.py
python src/eval_history.py
python src/semantic_ids.py
python src/run_tiger.py --stage val --version text --layers 2
bash src/queue_tiger_rest.sh   # image+text validation, then 6 test runs (many hours on a laptop GPU)
python src/eval_day10.py
python src/eval_day11.py nn
python src/eval_day11.py oracle
python src/eval_day11.py tiger
python src/eval_day13.py
pytest
```

## Demo

```bash
uv pip install -r requirements-demo.txt
python src/demo.py   # then open http://127.0.0.1:7860
```

Pick a customer and compare what each method recommends. It runs on your machine only; the H&M
images are not redistributed here.

## Notes

[Plan](notes/plan.md) · [Decisions](notes/decisions.md) · [Related work](notes/papers.md)
