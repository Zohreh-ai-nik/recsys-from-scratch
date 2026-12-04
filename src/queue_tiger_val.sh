#!/bin/bash
# Model-size check on validation (text codes). Run from the repo root.
for layers in 2 4; do
  .venv/bin/python -u src/run_tiger.py --stage val --version text --layers $layers \
    --max-epochs 30 --every 2 --patience 4
done
echo QUEUE_DONE
