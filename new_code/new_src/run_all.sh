#!/usr/bin/env bash
set -e

PY=python            # or absolute path to your conda/python env
SCRIPT=head_clustering_analysis_v2.py  # change if your file has a different name

models=(gemma2 gpt2)
thresholds=(0.50 0.35 0.25)

for model in "${models[@]}"; do
  for thr in "${thresholds[@]}"; do
    # ---- without overlap ----
    echo ">>> $model | thr=$thr | overlap=OFF"
    $PY "$SCRIPT" "$model" \
      --load-model-for-ranking \
      --threshold-only \
      --symmetric-matrix \
      --similarity-threshold="$thr"

    # ---- with overlap (+ merge) ----
    echo ">>> $model | thr=$thr | overlap=ON (merge)"
    $PY "$SCRIPT" "$model" \
      --load-model-for-ranking \
      --threshold-only \
      --symmetric-matrix \
      --allow-overlap \
      --merge-overlaps \
      --overlap-jaccard=0.8 \
      --similarity-threshold="$thr"
  done
done

