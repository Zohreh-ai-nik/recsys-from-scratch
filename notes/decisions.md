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

## Customers with no history (before Day 8)
- 411 of 4,840 test customers bought nothing in train (4,429 have history). They stay in the main
  evaluation and get a popularity list. Metrics with and without them: notes/results_history.csv.
- Warm Recall@12, all vs with history: SASRec (3 seeds) 2.97% vs 3.11%; popularity 3-day 2.19% vs
  2.22%. The ranking of SASRec above popularity is the same either way.

## Day 8: Semantic IDs
- Residual k-means, 3 levels x 256, written in torch (CPU, seeded, k-means++, up to 50 steps).
  Alternative: RQ-VAE as in TIGER; k-means is simpler and has no training settings to tune.
- text = 512-d text vector; imgtext = image and text unit vectors concatenated (1,024-d).
- 442 articles without an image use their text vector as the image vector; flagged image_missing.
- Fitted on all 105,542 articles, no purchase data. Cold items' content is assumed known.
- 4th digit numbers articles sharing the first three, in RANDOM order (seed 0). Reason: ids grow
  over time, so ordering by id would give cold items systematically untrained larger digits.
- Possible ablation: 32 codes per level (see papers.md, paper 3).
- Table: data/processed/semantic_ids.parquet.

## Day 9-10: TIGER
- Hugging Face T5 with the paper's sizes (d=128, FFN 1024, 6 heads x 64, dropout 0.1, ReLU,
  2,000 hashed user tokens, history 20). 4 layers = 4.8M parameters here (paper says ~13M;
  not reconciled). 2 vs 4 layers chosen on validation with text codes.
- AdamW, peak lr 1e-3, one epoch warm-up then inverse square-root decay, batch 512. The paper
  uses peak 0.01 and batch 256. Learning rate was not tuned.
- Every purchase with a predecessor is a training example. SASRec uses histories of 50, TIGER 20
  (as in the paper).
- Decoding: beam 50, restricted to codes of real candidate items, so no invalid IDs.
- Candidates = articles bought in sampled training data + every article first sold (to anyone)
  in the evaluated window (data/processed/launch_items.csv). This follows the cold-start
  assumption and does not use which customers bought them.
- Reported at two levels: item (all 4 digits, top 12 articles) and family (is the right 3-digit
  code in the top 12 generated families). Family numbers are NOT comparable with item numbers.
  Family truth differs between text and image+text codes, so compare each with baselines mapped
  to the same families.
- Same split, metrics and no-history fallback (14-day popularity) as SASRec. Epochs and size
  chosen on validation by warm item NDCG@12.
- TIGER's paper (section 4.3) already adds unseen items sharing the first three codes, with a cap
  epsilon. Our Day 13 hybrid = that idea + FashionCLIP ranking inside the family. Today's runs are
  plain constrained decoding (no epsilon).
- Size: 2 layers (2.6M parameters). Validation warm item NDCG@12 on text codes: 2 layers best
  1.84% (epoch 10); 4 layers 1.89% at epoch 10, where it was STOPPED early (not converged). The
  gap is smaller than the seed noise seen with SASRec (~0.10) and 4 layers costs twice the time.
- Test runs: 3 seeds per code version, epochs fixed from validation (text 10, image+text 14),
  test not used for any choice. Standard deviations cover training seed only, not the customer
  sample.
- Baselines at family level: each ranks 500 articles, mapped to families, first 12 kept
  (src/eval_day10.py). SASRec here is the saved seed-0 model, not a 3-seed mean. For customers
  without history, baselines can fill all 12 family slots but TIGER's fallback is only the
  families of 12 popular items; use the with-history rows (notes/results_tiger.csv) to avoid this.
- Added the new_colour / new_product split of cold results (same cold definition and metrics).

## Day 11: diagnosis and content baseline
- FashionCLIP nearest-neighbour baseline: score = similarity to the customer's recent items.
  Grid on validation only (image/text/both x mean/max x last 1/5/20/50), chosen by cold NDCG@12
  with new items only: both, max, last 50. The best value is at the edge of the grid and the top
  settings are nearly tied. 50 was added after seeing that 20 was best (validation only).
- Two pools. "New items only" (1,580 launch items) gives all 12 slots to new items; it is the bar
  for cold ranking, not a usable recommender (warm drops to ~0). "All items" uses TIGER's
  candidates. Customers without history get 14-day popularity.
- Candidate list of new items = items first sold in the window. This relies on future sales to
  know WHICH items launch (not who buys them), an assumption that matters most for this pool.
- Oracle: each (customer, new item) pair is ranked inside the group sharing the item's true first
  1/2/3 digits; customers with history only.
- TIGER diagnostics use 200 beams (needed for 100 families), so family@12 differs slightly from
  Day 9-10 (50 beams): cold 1.47% vs 1.37% text, 1.34% vs 1.24% image+text.
- Found: run_tiger.py's VALIDATION cold label used only the sampled train, against the project
  definition. Test labels are correct and epochs were chosen on warm items, so no reported test
  number changes; the cold numbers in notes/tiger/val_*.json are not reliable.
- Learning-rate / 50-item-history sweep skipped: each validation run took 1-2 hours on the GPU,
  so it did not fit the 3-hour limit.

## Day 13: slot-splitting and family-then-similarity hybrids
- W (slots for SASRec; the other 12-W go to FashionCLIP-ranked new items) tried at 12, 11, 10, 9,
  8, 6, 4, 0 on validation; rule: maximise overall Recall@12. Result: W=12, i.e. no new slots.
- The validation SASRec is trained without the validation window; the saved weights include it and
  would leak. Test seed 0 uses the saved weights; seeds 1 and 2 are retrained (no saved weights).
- Customers without history get no new items (SASRec's popularity fallback fills the list).
- Family-then-similarity: 12 TIGER families (50 beams), the most similar new item in each family
  that has one, placed FIRST, then SASRec picks. Putting them last would likely raise NDCG; not
  tried, to avoid choosing on test.
- An earlier draft (rule: lose at most 5% warm recall) was stopped on user instruction before it
  wrote any test result.

## Day 14: write-up and demo
- Final table in the README is assembled from saved results; no new test choices.
- Demo is local only (no public share link): H&M data may not be redistributed. It uses saved
  seed-0 weights; its slot slider is for illustration, not for choosing a setting. Gradio
  analytics switched off.

## TIGER tuning sweep (after Day 14), validation only
- Text codes, 2 layers: lr 3e-3 and 1e-2 at history 20, then history 50 at the best of the three
  rates (one seed each, same early stopping as before). Batch stays 512. Not a full grid.
- Compared with the earlier lr 1e-3 / history 20 run (warm NDCG@12 1.84%, Recall@12 2.39%), using
  the same validation labels as that run so the numbers are comparable.
- The test window is not used.
- Results (validation warm Recall@12 / NDCG@12, text codes, one seed each):
  lr 1e-3 h20 2.39 / 1.84 (best epoch 10); lr 3e-3 h20 2.48 / 1.88 (10); lr 1e-2 h20 1.15 / 0.76,
  loss became nan; lr 3e-3 h50 2.71 / 1.98 (epoch 30 = the cap, so possibly not converged).
  SASRec on the same window: 3.04 / 2.23.
- Reported test numbers still use lr 1e-3 / history 20. Test was not rerun.
