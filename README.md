# 149_CV4AnimalCLEF

This repository contains the code used by team `149_CV4Animal` for the
AnimalCLEF 2026 individual animal re-identification and discovery task.

## Main Paper Pipeline

The main reproducibility path for the working note is the V2
Prototype-EMA / ProtoNCE / Prototype-Constrained Discovery Clustering
(PCDC) pipeline:

- `train_common_v2.py`
- `train_lynx_v2.py`
- `train_salamander_v2.py`
- `train_sea_turtle_v2.py`
- `predict_texas.py`
- `check_submission_clusters.py`

See `README_V2_PIPELINE.md` for the method overview and command examples.
The older lookup + DBSCAN baseline is summarized in `README_TRAIN_COMMON.md`.

## Exploratory Experiments

Later v3/v4 and pair/graph repair experiments are archived under
`experiments/v3_v4/`. These files are kept separate because they were
post-PCDC exploratory experiments and are not required to reproduce the
main ProtoNCE/PCDC submission reported in the paper.

## Data And Artifacts

Dataset files, training runs, model checkpoints, caches, and submission CSV
artifacts are intentionally not tracked in this repository.
