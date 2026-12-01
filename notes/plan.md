Create notes/plan.md with this 2-week plan:

Goal: show whether new (cold) fashion items collapse in a generative recommender (TIGER),
and whether image+text Semantic IDs plus similarity ranking fix it. H&M dataset.

Week 1:
- Day 1: download H&M, sample ~50k customers, time split (train past weeks, test last week), count cold items
- Day 2: evaluation code: Recall@12, NDCG@12, split by warm vs cold items, with pytest tests
- Day 3: baselines: popularity, item-similarity
- Day 4-5: SASRec with RecBole (PyTorch)
- Day 6: FashionCLIP embeddings for item images + text
- Day 7: catch-up, README results

Week 2:
- Day 8: Semantic IDs with residual k-means (text-only and image+text)
- Day 9-10: train small TIGER (open-source implementation)
- Day 11: show cold-start collapse with text codes
- Day 12: image+text codes
- Day 13: hybrid: generate family, rank items inside by FashionCLIP similarity
- Day 14: results table, README, Gradio demo
Fallback: if TIGER not working by day 10, compare two-tower with ID vs FashionCLIP embeddings on cold items.