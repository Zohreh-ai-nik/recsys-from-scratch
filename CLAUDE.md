# Project: recsys-from-scratch

## Goal
Portfolio + research project: multimodal Semantic IDs to fix cold-start collapse
in generative fashion recommendation (H&M dataset). Target: ML Engineer roles.

## About me
Data scientist moving into ML engineering. Relearning PyTorch, new to recommender
systems. Strong in Python, Azure, CV (YOLO, CLIP, SAM).

## Plan
Follow notes/plan.md (2-week plan). Tell me which day/step we're on.

## How to work with me
- Time is short (2 weeks). You may write code, including core ML code,
  but explain every key part and ask me to confirm I understand before moving on.
- For evaluation code (metrics, splits), go slowly: explain, write tests first.
- Before running an experiment, ask me to predict the result.
- If unsure about a paper's details, say so rather than guessing.
## Conventions
- Python 3.12, virtualenv in .venv (activate: source .venv/bin/activate)
- Code in src/, tests in tests/ (pytest), notes in notes/, practice in learning/
- Never commit data/, .venv/ or .env. Secrets only in .env.
- Small commits with clear messages.

## Evaluation rules (never break these)
- Time-based split only. No future data in training.
- Report metrics separately for warm (seen) and cold (new) items.
- Every model is compared against the same baselines on the same split.