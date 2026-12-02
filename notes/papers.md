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
This is a claim relative to this one paper; check it against the other papers before the README.

**Ideas to borrow.** Report cold items by "all code tokens seen" / "prefix seen"; include
SASRec as the non-generative reference (done).

**Caveats.** First-version preprint with unfilled conference placeholders. In Table 1 some
Recall@20 values exceed Hit@20 (e.g. SASRec on Sports, seen), which per-user definitions would
not allow, so treat exact numbers with care. Codebook sizes, tokenizer training and beam size
were not found in the text.

## Not yet read
- Reproducibility study of cold-start in generative recommenders (arXiv:2603.29845)
- VBPR (2016)
