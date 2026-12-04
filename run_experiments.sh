#!/usr/bin/env bash
# Runs the experiments reported in the paper, one after another, and evaluates each model.
#   bash run_experiments.sh    # small, base, large + ablations (~4.5-5 h on an M4 Pro)
# Every model is trained on all data (incl. the toy train set) and can be submitted as-is.
# On macOS, prefix with `caffeinate -i` so the machine does not sleep during the night.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

SMALL=KBLab/electra-small-swedish-cased-discriminator  # 16M params
BASE=AI-Sweden-Models/ModernBERT-base                 # 150M params
LARGE=AI-Sweden-Models/ModernBERT-large               # 395M params

run() {  # name, then train.py arguments
  local name=$1; shift
  if [ -f "models/$name/eval.json" ]; then echo "skip $name (done)"; return; fi
  local resume=""  # an interrupted run continues from its last checkpoint
  if compgen -G "models/$name/checkpoints/checkpoint-*" >/dev/null; then resume="--resume"; fi
  echo "=== $name: $(date) $resume"
  python train.py --bf16 --output "models/$name" "$@" $resume 2>&1 | tee -a "logs/$name.log"
  python evaluate_model.py --model "models/$name" --output "models/$name/eval.json" 2>&1 | tee -a "logs/$name.log"
}

# Ablations (*-human-only): same model trained without the synthetic (corrupted) data.
run small --model $SMALL --lr 1e-4
run small-human-only --model $SMALL --lr 1e-4 --sources dalaj scala
run base --model $BASE
run base-human-only --model $BASE --sources dalaj scala
run large --model $LARGE --lr 1.5e-5 --batch-size 16 --grad-accum 2  # same effective batch (32); fits in 24 GB
echo "=== done: $(date)"
