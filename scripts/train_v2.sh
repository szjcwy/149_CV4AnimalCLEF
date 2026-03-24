#!/bin/bash
set -e

# Environment required by v2 pipeline.
# From legacy notes: conda activate /data2/CL/conda_envs/animal
if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
fi

if command -v conda >/dev/null 2>&1; then
  # new conda CLI may not have activate in non-shell mode; use conda run fallback.
  if conda info --base >/dev/null 2>&1 && conda env list >/dev/null 2>&1; then
    # Assume conda is properly configured for shell.
    conda activate /data2/CL/conda_envs/animal || true
  fi
fi

# Example usage:
# bash scripts/train_v2.sh SalamanderID2025 /data2/CL/AnimalCLEF/animal-clef-2026 /data2/CL/AnimalCLEF/experiment_v2
# dataset={LynxID2025,SalamanderID2025,SeaTurtleID2022,TexasHornedLizards} root=/data2/CL/AnimalCLEF/animal-clef-2026 outdir=/data2/CL/AnimalCLEF/experiment_v2 bash scripts/train_v2.sh

DATASET=${1:-SeaTurtleID2022}
ROOT=${2:-/data2/CL/AnimalCLEF/animal-clef-2026}
OUTDIR=${3:-/data2/CL/AnimalCLEF/experiment_v2_attempt}

mkdir -p "$OUTDIR"

cd /data2/CL

nohup python -u -m AnimalCLEF.v2.cli \
  --dataset "$DATASET" \
  --root "$ROOT" \
  --out-dir "$OUTDIR" \
  --save-submission \
  --device cuda:0 \
  --log-every 5 \
  > "$OUTDIR/train_${DATASET}_$(date +%Y%m%d_%H%M%S).log" 2>&1 &

