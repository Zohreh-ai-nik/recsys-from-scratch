# Related work

## 1. Can Generative Recommendation Reach Cold Items? (Peng et al., 2026)
arXiv:2607.21101v1. Code: https://github.com/Lucas-PJ/GRColdItemReachability
(read from the HTML version; figures not inspected).

**What they did.** Asked whether Semantic-ID generative recommendation (TIGER) can reach items
that appear only after training. They split by absolute time into five windows (testing on
W3-W5), report seen and unseen items separately, and compare TIGER with SASRec on Amazon
Beauty / Sports / Toys, Sephora, WikiLife and two Weibo datasets. They break unseen items down
by whether their code tokens and code prefixes occurred in training.

**What they found.** TIGER and SASRec both largely collapse on unseen items (e.g. Beauty Hit@20:
TIGER 0.013 seen, 0.0002 unseen; SASRec 0.084 seen, 0.004 unseen). Items with a code token never
seen in training are never hit. Seen tokens are not enough: hits concentrate where the longer
code prefix was also seen. Their explanation: the decoder walks the token paths it learned.

**Fixes they tried** (diagnostic variants, not proposed as final models):
- factorised codes (OPQ) instead of residual codes: helps unseen items on some datasets only;
- scoring candidates by dot product with an item vector (SID + content) instead of generating
  codes: the largest unseen gains on several datasets, usually at a cost on seen items;
- extra text / edge context in the decoder: helps mainly on the dynamic datasets.
None removes the cold-start limit.

**How our project differs.**
- Domain: H&M fashion. They use no fashion data.
- Codes: we compare text-only with image+text Semantic IDs. They report no image or multimodal
  codes (their text does not name the encoder).
- Fix: generate the code family, then rank items inside it by FashionCLIP similarity. They do
  not test this.
- Metrics: Recall@12 and NDCG@12, so the numbers are not comparable with theirs.

**What is NOT new in our project.** Showing that TIGER collapses on cold items under a time
split. We should present it as a replication on fashion data. Their candidate-scoring variant is
also close in spirit to our similarity ranking.

**Answer to "hasn't this been done?"** "The collapse has, by Peng et al. 2026, on other domains.
I ask whether image information in the codes, plus similarity ranking inside a generated code
family, helps on fashion, where looks matter."
Checked against the two papers in this file only; check the others before the README.

**Ideas to borrow.** Report cold items by "all code tokens seen" / "prefix seen"; include
SASRec as the non-generative reference (done).

**Caveats.** First-version preprint with unfilled conference placeholders. In Table 1 some
Recall@20 values exceed Hit@20 (e.g. SASRec on Sports, seen), which per-user definitions would
not allow, so treat exact numbers with care. Codebook sizes, tokenizer training and beam size
were not found in the text.

## 2. LAMIA: Learning Multi-Aspect Item Palette (Liu et al.)
arXiv:2409.07276v3 (text extracted from the PDF).

**What it is.** A new way to build Semantic IDs: an LLM (OPT-350M) learns several parallel
"aspect" tokens per item from text attributes, then K-means. TIGER is one of the baselines.

**H&M data.** 15,889 items, 45,000 users, average history 8.67; history capped at 20.

**Split.** 40,000 users for finetuning and 5,000 for test; the last item of a sequence is the
prediction target. No time-based split is described. How the subset was sampled and a validation
set are not described.

**Cold items.** Not evaluated. Cold-start and long-tail appear only as motivation; no separate
results for unseen items are reported.

**H&M results (Recall@5 / NDCG@5, %).** SASRec 12 layers 14.00 / 12.23; LAMIA 11.50 / 9.17;
LC-Rec 9.34 / 7.84; TIGER with BERT-base 5.42 / 4.27; TIGER with a 3-layer transformer
1.04 / 0.75. They suggest H&M content is hard to tokenize because similar descriptions belong to
items differing in colour or type.

**How our project differs.**
- Time-based split, so no future purchases are used in training.
- Cold items are defined and reported separately.
- Image+text codes; the item content they describe is text only.
- A fix aimed at cold items (rank inside the generated family by FashionCLIP similarity).
- Their numbers are not comparable with ours (different items, users, split, target and K).

**Lessons for us.** H&M with TIGER is not new. SASRec beat every Semantic-ID method on H&M here,
and TIGER depended heavily on the size of its recommender, so a weak small TIGER should not be
read as proof that Semantic IDs fail.

**What it means for us.**
- Semantic IDs: they cluster text embeddings with K-means after PCA and add an extra index token
  for collisions, so our extra digit is the same kind of solution. Their text-only codes struggled
  on H&M, which is one reason to try images.
- Novelty: overlaps on "generative recommendation with Semantic IDs on H&M". Does not overlap on
  cold items, the date split or images.

## 3. Cold-Starts in Generative Recommendation: A Reproducibility Study (Zhang et al., 2026)
arXiv:2603.29845v3 (text extracted from the PDF). Code: https://github.com/zhangzhen-research/ColdGenrec

**What they did.** Compared eight generative recommenders plus SASRec and GRU4Rec on Amazon Toys,
MicroLens and Steam, under new-user and new-item settings. Leave-one-out split; an item is cold if
absent from training. No fashion data.

**What they found (Recall@10).**
- New items are much harder than new users.
- TIGER: warm 0.065-0.072, cold 0.0034-0.0043. SASRec cold 0.0007-0.0015.
- Textual identifiers (item titles) do much better on cold items (TIGER-style Semantic IDs lose to
  them) but worse on warm ones.
- Why Semantic IDs fail: decoding is restricted to existing code paths and leans to branches seen
  in training. For cold items, accuracy is already low at the first code (0.068) and falls further
  (0.037, 0.027).
- Codebook size 32 instead of 256 doubled TIGER's cold Recall on Amazon Toys (0.0034 to 0.0068)
  at some warm cost (0.065 to 0.060).
- A larger model helps a little and does not close the gap.

**What it means for us.**
- Semantic IDs: keep 3 x 256 as the main setting; a 32-code version is a worthwhile ablation.
- Our Day 13 hybrid still needs the model to generate the right family. If the first code is
  usually wrong for cold items, ranking inside the family cannot rescue them. Measure first-code
  accuracy for cold items before building the hybrid.
- Novelty: overlaps on showing and explaining the cold collapse of TIGER. We found no image-based
  codes (their text does not describe the item encoder), no similarity re-ranking and no fashion
  data in it.

## TIGER's own cold-start method (Rajput et al., 2023, arXiv:2305.05065, section 4.3)
The model generates Semantic IDs; unseen items sharing the first three codes are added to the
candidates, capped at a share epsilon of the list. So "generate the family, then add new items" is
NOT new. Our addition would be ranking inside the family by FashionCLIP similarity.

## Overall novelty claim (based only on these three papers; no wider search done)
Not new: TIGER on H&M (LAMIA); TIGER collapsing on cold items (papers 1 and 3).
Still open as far as these three go: image+text versus text-only Semantic IDs for cold items on
fashion with a date split, and ranking inside a generated code family by FashionCLIP similarity.

## Not yet read
- VBPR (2016)
