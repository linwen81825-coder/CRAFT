#!/usr/bin/env bash
# Serial by default. A failure stops the queue before starting another experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${OUTPUT_ROOT:-outputs/source_recheck}"
mkdir -p "$root"
for dataset in ${DATASETS:-trec6 subj}; do
  for method in ${METHODS:-ub_smoe fedemoe fed_moe}; do
    python -u algorithms/source_recheck.py --dataset "$dataset" --method "$method" \
      --output_dir "$root/$dataset" "$@" 2>&1 | tee -a "$root/${dataset}_${method}.log"
  done
done
