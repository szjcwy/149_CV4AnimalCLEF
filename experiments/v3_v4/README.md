# V3/V4 Exploratory Experiments

This directory archives post-PCDC experiments from the AnimalCLEF 2026
project. These files are intentionally isolated from the repository root.

## Status

- The paper's main reproducibility path is the root-level V2 PCDC pipeline.
- The code in this directory explores later v3/v4 directions, including
  local reranking, graph gating, species-specific inference, pair classifiers,
  and PairMatchNet experiments.
- These experiments are useful for understanding project evolution, but they
  are not required to reproduce the main `submission0314_01.csv` ProtoNCE/PCDC
  result described in the working note.

## Included Code

- `train_common_v3.py`, `train_common_v3_new.py`, `train_common_v4.py`
- Species entrypoints for v3 and v4 training.
- V4 rerun and aggregation scripts.
- Representative Lynx pair/graph pipelines.
- Supporting model definitions in `models/`.
- Project summaries documenting the experimental conclusions.

## Usage

Run scripts from this directory so local imports resolve against the archived
experiment files:

```bash
cd experiments/v3_v4
python train_lynx_v4.py --help
```

These scripts expect the same external dependencies as the main project, plus
additional packages used by the exploratory graph and local-reranking code.
They may also require checkpoints or generated feature files that are not
tracked in this repository.
