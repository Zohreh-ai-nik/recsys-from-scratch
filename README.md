# Cold-start in generative fashion recommendation (H&M)

Can image + text information stop **new items** from disappearing in a generative recommender?

**Status: work in progress.** A small TIGER is trained and new items do collapse: none is hit at
item level, with text or with image+text Semantic IDs. Neither hybrid improves overall accuracy:
reserving slots for new items finds some of them but costs more on older items.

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

## Results so far

Test set: 4,840 customers (4,732 with a warm purchase, 956 with a cold purchase).

| Model | Warm Recall@12 | Warm NDCG@12 | Cold Recall@12 |
|---|---|---|---|
| SASRec (mean of 3 seeds) | **2.97%** (std 0.17) | **2.26%** (std 0.10) | 0 |
| TIGER, text codes (3 seeds) | 2.44% (std 0.05) | 2.01% (std 0.04) | 0 |
| TIGER, image+text codes (3 seeds) | 2.44% (std 0.08) | 2.01% (std 0.06) | 0 |
| FashionCLIP nearest neighbours, new items only | 0.12% | 0.07% | **4.12%** |
| Popularity, last 3 days (main baseline) | 2.19% | 1.25% | 0 |
| Popularity, last 14 days | 2.14% | 1.38% | 0 |
| Popularity, last 28 days | 1.98% | 1.29% | 0 |
| Popularity, last 7 days | 1.88% | 1.16% | 0 |
| Item co-purchase similarity | 1.36% | 0.79% | 0 |
| Popularity, all time | 0.79% | 0.57% | 0 |

Apart from TIGER and the content baseline, these models can only recommend items seen in training,
so their cold score is zero by construction. The "new items only" content baseline gives every slot
to new items, so it is a bar for cold ranking rather than a usable recommender (random: about 0.8%). TIGER can generate new items, but they take only 0.04-0.09% of its recommendation
slots although they are 2.2% of its candidates.

### Hybrids

New-item slots are filled by FashionCLIP similarity. On validation, overall Recall@12 was highest
with no reserved slots (2.65%); 1 slot gave 2.59% overall and 1.24% on new items, 3 slots 2.47% and
2.53%. TIGER-family-then-similarity on test (seed 0):

| Model | Warm Recall@12 | Cold Recall@12 | Overall Recall@12 |
|---|---|---|---|
| SASRec alone | 3.03% | 0 | 2.87% |
| Families from text codes | 2.55% | 0.94% | 2.51% |
| Families from image+text codes | 2.67% | 0.69% | 2.60% |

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
- TIGER is smaller than in the paper and its learning rate was not tuned.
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

## Notes

[Plan](notes/plan.md) · [Decisions](notes/decisions.md) · [Related work](notes/papers.md)
