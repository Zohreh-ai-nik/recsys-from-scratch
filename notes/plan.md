# 2-week plan

Goal: show whether new (cold) fashion items collapse in a generative recommender
(TIGER), and whether image+text Semantic IDs plus similarity ranking fix it.
Dataset: H&M Personalized Fashion Recommendations.

Working style: Claude builds and decides sensible defaults; I supervise.
See CLAUDE.md.

## Week 1
- [x] Day 1: data + split. 50k sampled customers; test = last 14 days
      (2020-09-09..2020-09-22); cold labelled against the FULL train.
      Test: ~19k rows (≈17.4k warm, ≈1.7k cold), 4,840 test customers.
- [x] Day 2: evaluation code: Recall@12, NDCG@12, warm vs cold, with pytest tests.
- [x] Day 3: baselines (warm Recall@12; cold = 0 for all):
      popularity all-time 0.79% | popularity last-14d 2.14% (main baseline) |
      item-similarity 1.36%
- [ ] Day 4-5: SASRec (RecBole or plain PyTorch if RecBole fails on Python 3.12).
      Check GPU first.
- [ ] Day 6: FashionCLIP embeddings for item images + text.
- [ ] Day 7: catch-up, README results.

## Week 2
- [ ] Day 8: Semantic IDs with residual k-means (text-only and image+text).
- [ ] Day 9-10: train small TIGER (open-source implementation).
- [ ] Day 11: show cold-start collapse with text codes.
- [ ] Day 12: image+text codes.
- [ ] Day 13: hybrid: generate family, rank items inside by FashionCLIP similarity.
- [ ] Day 14: results table, README, Gradio demo.

Fallback: if TIGER isn't working by day 10, compare two-tower with ID vs
FashionCLIP embeddings on cold items.

## Open items
- Count test customers with no training history; decide: exclude or report separately.
- Split cold items into "new colour of existing product" vs "completely new product"
  (using product_code).
- Choose the popularity window (14d) on a validation week instead of the test set.