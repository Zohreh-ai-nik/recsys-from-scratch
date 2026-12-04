# Cold-start fashion recommenders: what the recent papers show

No paper I found tests generative recommenders with Semantic IDs on H&M with a time-based split and separate warm and cold scores. The hybrid idea itself, a generative model proposing candidates that something content-based then rescores, already exists and helps on new items in Amazon and game data. A contribution here is therefore a careful fashion evaluation plus a family-then-similarity variant, not a new architecture.

## Generative models on new items

Semantic-ID generators such as TIGER collapse on items they never saw. A 2026 reproducibility study with a temporal item cold-start split reports TIGER Recall@10 of 0.0712 warm against 0.0031 cold on Amazon Toys, with the same pattern on MicroLens and Steam, while atomic-ID models score exactly zero and text-title identifiers keep 0.0312 cold at a lower warm score of 0.0416 ([Zhang 2026](https://doi.org/10.48550/arXiv.2603.29845)). A second temporal study finds TIGER's hit rate on unseen items is close to zero on all seven datasets, including 0.000 against 0.337 on Sephora, and that sharing every token with training items is not enough to be reachable. Even with the first two tokens forced, unseen-item accuracy stays around 0.004 to 0.015 ([Peng 2026](https://doi.org/10.48550/arXiv.2607.21101)). A related result explains part of this: the extra token that separates colliding codes is unpredictable for unseen items, which hurts cold-start generalisation ([Zhang 2025](https://doi.org/10.48550/arXiv.2509.16446)). Our fourth digit has that problem.

TIGER's own paper already contains a family-style fix: unseen items that share the first three codewords with the generated code are added to the candidate list, capped by a mixing fraction ([Rajput 2023](https://doi.org/10.48550/arXiv.2305.05065)).

## Hybrids that work, and their costs

Hybrids recover cold items but pay somewhere. LIGER takes beam-search candidates, unions them with the cold items and reranks by text similarity, lifting cold Recall@10 on Beauty from 0.0 to 0.101, but only to 0.015 on Steam, and cold recall fell as the candidate set grew ([Yang 2024](https://doi.org/10.48550/arXiv.2411.18814)). Its cold sets are tiny (43 to 400 items) under leave-one-out. SpecGR drafts candidates with a content model and verifies them with the generative model; it roughly matches TIGER on seen items and adds unseen recall, yet a plain text-based model (Recformer) beats it on unseen items in two of the three datasets, and training costs about 2.6 times as many GPU hours ([Ding 2026](https://doi.org/10.1609/aaai.v40i17.38486)). Replacing exact code decoding with candidate scoring greatly raises unseen hit rate but lowers seen performance on some datasets ([Peng 2026](https://doi.org/10.48550/arXiv.2607.21101)). Cold-start collapse is also described as a general failure mode of the paradigm ([Shen 2026](https://doi.org/10.48550/arXiv.2603.14259)) (not read in full).

## Fashion and H&M results

On H&M, simple baselines are strong. Kaggle's leading solutions pair several candidate-retrieval strategies with gradient-boosted rankers; one write-up of the first-place entry calls it feature engineering plus GBDT ([write-up](https://goldandrabbit.github.io/2022/05/15/H&M%20Recommendation%20Competition%20Top1%20%E6%96%B9%E6%A1%88)), and a 45th-place team reports 0.0292 MAP@12 from two retrieval strategies and LightGBM/DNN rankers ([repository](https://github.com/Wp-Zhang/H-M-Fashion-RecSys)). That competition scores a full-catalogue week and has no cold-item track. With an 80/20 temporal split, item-based collaborative filtering (NDCG@12 0.064) clearly beat VBPR run on any of six image, text or multimodal feature sets, which all landed near 0.026 to 0.030, with text features best ([Rippberger 2026](https://ceur-ws.org/Vol-4188/paper1.pdf)). For new H&M items specifically, a preliminary study hid a random 10% of items, matched each to its most similar existing item and recommended that item's co-purchases; text embeddings reached a top-5 hit rate of about 0.40 and a generic image model about 0.13 to 0.14, though the abstract and results disagree on the headline figure ([Goldstein 2023](https://aisel.aisnet.org/sigdsa2023/4)). LAMIA uses H&M for generative sequential recommendation and is second to a deep SASRec there, with no new-item analysis ([Liu 2024](https://doi.org/10.48550/arXiv.2409.07276)) (not read in full). FashionCLIP, the embedding we use, was trained on Farfetch product image-text pairs ([Chia 2022](https://doi.org/10.1038/s41598-022-23052-9)) (not read in full).

## Where a contribution can sit

1. **Setting.** Peng 2026 uses Sephora (beauty), the reproducibility study uses Toys, MicroLens and Steam, and LIGER and SpecGR use Amazon. None used H&M with a time split and a cold-item definition, so a fashion evaluation is open as far as these searches show.
2. **New colours.** In fashion, many cold items are new colours of known products. Whether their code prefix matches the sibling product and whether similarity ranking finds them was not tested in anything I found; our Day 7 split already separates this case.
3. **Family-then-similarity.** This is close to TIGER's own mixing, LIGER and SpecGR, so it should be presented as a variant and compared directly against them, not as new.

## Changes to the plan

- Add a no-TIGER cold baseline (FashionCLIP nearest neighbours of the user's recent items), as in Goldstein 2023, so we see whether TIGER adds anything.
- On Day 13, include TIGER's own mixing, a LIGER-style rerank and a candidate-scoring variant next to our hybrid.
- Keep item-based CF in every table, since it beat feature models on H&M.
- Expect modest gains and a warm-accuracy cost, as in LIGER, SpecGR and the scoring variant.
- Add a variant without the fourth digit, following purely semantic indexing.
- Claim wording: "tested whether image+text codes and family-then-similarity ranking help new items on H&M with a leakage-free time split", with "as far as I found".

## Additional sources

A 2026 analysis of codebook Semantic IDs suggests using SID generation as a cold-start channel alongside dense or business-aware components ([Gusak 2026](https://doi.org/10.1145/3773078.3831806)) (not read in full). SASRec is the baseline sequence model ([Kang 2018](https://doi.org/10.1109/ICDM.2018.00035)) (not read in full).

Coverage: the papers I read came to me as an automatic summary of their full text, not the text itself, so check an exact number against the paper before you reuse it. No paper-search connector was connected, so the search ran on the web alone and may have missed recent preprints, and I did not walk citations from the main hits.
