#!/bin/bash
# 2 layers (chosen on validation). Image+text validation, then test runs. Run from the repo root.
set -e
run() { .venv/bin/python -u src/run_tiger.py --layers 2 "$@"; }
run --stage val --version imgtext --max-epochs 30 --every 2 --patience 4
for seed in 0 1 2; do
  for version in text imgtext; do
    echo "== test $version seed $seed"
    run --stage test --version $version --seed $seed
  done
done
echo QUEUE_DONE
