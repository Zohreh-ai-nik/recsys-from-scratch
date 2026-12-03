# Cold-start in generative fashion recommendation (H&M)

Can image + text information stop **new items** from disappearing in a generative recommender?

**Status: work in progress.** Baselines, SASRec, item embeddings and Semantic IDs are done. The
generative model (TIGER) is next, so the question above is not answered yet.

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
| Popularity, last 3 days (main baseline) | 2.19% | 1.25% | 0 |
| Popularity, last 14 days | 2.14% | 1.38% | 0 |
| Popularity, last 28 days | 1.98% | 1.29% | 0 |
| Popularity, last 7 days | 1.88% | 1.16% | 0 |
| Item co-purchase similarity | 1.36% | 0.79% | 0 |
| Popularity, all time | 0.79% | 0.57% | 0 |

All of these models can only recommend items seen in training, so their cold score is zero by
construction.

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
pytest
```

## Notes

[Plan](notes/plan.md) · [Decisions](notes/decisions.md) · [Related work](notes/papers.md)
