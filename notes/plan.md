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
- [x] Day 4-5: SASRec (plain PyTorch). Test, 3 seeds: warm Recall@12 2.97% (std 0.17),
      warm NDCG@12 2.26% (std 0.10), cold 0. Popularity last-3d (new main baseline,
      chosen on validation): warm Recall 2.19%, NDCG 1.25%.
- [x] Day 6: FashionCLIP embeddings for 105,542 articles (442 without image; all 518
      cold test items in the sample have one). Neighbours share product type: image 73%
      (chance 5%).
- [x] Day 7: README with results. Cold test items (518): 225 new colours of existing
      products, 293 completely new products.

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
- Report cold results separately for new_colour and new_product (data/processed/cold_types.csv).
- Before Day 8: read the cold-start reproducibility study (arXiv 2603.29845).
- Day 9-10: check TIGER size on validation before drawing conclusions.
