# Decisions

## Days 1-3 (recorded later, from code, commits and plan)
- Test = last 14 days; cold = item absent from the FULL train. Reason: no leakage, true new items.
- 50k sampled customers (seed 42), sampled after split and cold labelling. Reason: fits the laptop.
- Metrics: Recall@12 and NDCG@12, for all / warm / cold.
- Baselines: popularity (several windows) and item co-purchase similarity.

## Day 4-5: SASRec
- Plain PyTorch, not RecBole. Reason: uses our split and metrics directly, fewer compatibility risks.
- torch 2.14.1+cu130 to match driver CUDA 13.0.
- Full softmax cross-entropy instead of the paper's one-negative BCE. Reason: usually trains a
  stronger model and fits in 6 GB. Alternative: BCE or sampled softmax (needed if memory runs out).
- Validation = last 14 days of train. All SASRec choices made there; selection by warm NDCG@12.
- Learning rate 3e-3. Validation NDCG: default 0.0219, dim 128 0.0218, dropout 0.5 0.0207,
  max-len 20 0.0211, lr 3e-3 0.0223. Differences are within noise (one seed each).
- 10 epochs (best on validation), then retrain on all of train; 3 seeds.
- Re-buying is allowed in recommendations, as in the baselines.
- Main popularity baseline is now the 3-day window (best on validation, warm Recall 2.36% vs
  1.99% for 14 days). The old 14-day choice had been made by looking at test.
- Customers with no training history (411 of 4,840) stay in the main metrics and get popular
  items (14-day window); results without them are also saved. Reason: keeps one test population.

## Day 6: FashionCLIP embeddings
- Model patrickjohncyh/fashion-clip, frozen (no fine-tuning). Reason: pretrained on fashion,
  and it uses no purchase data, so it cannot leak test information.
- 512-d image and text vectors stored separately, L2-normalised, in data/processed/fashionclip.npz,
  so text-only and image+text codes can be built from the same file.
- Text = name, product type, colour, appearance, description (CLIP cuts at 77 tokens).
- All articles embedded. Those without an image get a zero image vector and has_image=False.
  How Day 8 handles them is still to be decided.
- Images read from data/h-and-m-personalized-fashion-recommendations/ (500 sampled files
  matched the competition zip byte for byte).

## Cold-start information assumption (before Day 7)
Assumption: on the prediction date, the photos and descriptions of all items that launch during
the test period are already known (planned collections), but none of their sales are. This is the
standard cold-start assumption. Limitation: real catalogues may add items at short notice.

## Day 7
- Cold items are further labelled new_colour / new_product by product code (first 7 digits of
  article_id), against the FULL train. This is a breakdown only; the cold definition is unchanged.
- Stored in data/processed/cold_types.csv; test.parquet is left as it was.
- PyTorch moved to requirements-torch.txt: its package index stopped requirements.txt resolving.
- Renamed the empty READEME.md to README.md.
