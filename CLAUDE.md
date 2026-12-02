# Project: recsys-from-scratch

## Goal
Portfolio + research project: multimodal Semantic IDs to fix cold-start collapse
in generative fashion recommendation (H&M dataset). Target: ML Engineer roles.

## About me
Data scientist moving into ML engineering. New to recommender systems.
Strong in Python, Azure, CV (YOLO, CLIP, SAM). I supervise; you build.

## Plan
Follow notes/plan.md. At the start of each step, say which day/step we're on.

## How to work with me
- You write all the code (including core ML code), run it, and fix errors yourself.
- Do NOT ask me to choose between options or to predict results. Pick the best
  option yourself and continue.
- Only stop and ask me before:
  - deleting or overwriting data,
  - changing the train/test split, the cold definition, or the metrics,
  - installing large/system-level things (CUDA, drivers, sudo),
  - spending money (cloud GPUs, paid APIs).
- At the end of each step, give me a short summary in plain, simple English:
  1. What you did (2-3 lines)
  2. Results, with a one-line explanation of what they mean
  3. Choices you made and why (and the main alternative)
  4. Anything that looks wrong or risky
  5. Next step
- Record every decision and its reason in notes/decisions.md.
- Update notes/plan.md (mark steps done, add key results).
- Commit after each completed step with a clear message.
- If unsure about a paper's details or a library's behaviour, check the docs or
  say so; don't guess.

## Conventions
- Python 3.12 via uv, virtualenv in .venv (activate: source .venv/bin/activate)
- Code in src/, tests in tests/ (pytest), notes in notes/, practice in learning/
- Never commit data/, .venv/ or .env. Secrets only in .env.
- Small commits with clear messages.

## Evaluation rules (never break these)
- Time-based split only. No future data in training.
- Cold = item never sold to ANY customer in the full training period.
- Report metrics separately for warm (seen) and cold (new) items.
- Every model is compared against the same baselines on the same split.
- Write tests first for metrics and split code.
- Don't tune settings on the test set; if you do, say so clearly.