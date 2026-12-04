#!/bin/bash
# VALIDATION ONLY. Learning rate (history 20), then history 50 at the best rate.
# Compare with the earlier run: text codes, 2 layers, lr 1e-3, history 20.
# Run from the repo root.
set -e
run() { .venv/bin/python -u src/run_tiger.py --stage val --version text --layers 2 \
          --max-epochs 30 --every 2 --patience 4 "$@"; }
for lr in 3e-3 1e-2; do
  echo "== lr $lr history 20"
  run --lr $lr
done
best=$(.venv/bin/python -c "
import json
ndcg = lambda lr: json.load(open(f'notes/tiger/val_text_L2_lr{lr}.json'))['best']['ndcg']
print(max(['0.001', '0.003', '0.01'], key=ndcg))")
echo "== lr $best history 50"
run --lr $best --history 50
echo QUEUE_DONE
