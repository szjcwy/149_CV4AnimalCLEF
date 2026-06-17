# V4 Task And Current Implementation

## Abstract
This project targets the AnimalCLEF 2026 individual re-identification clustering task across four species: `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, and `TexasHornedLizards`. The current `v4` codebase replaces simple fixed-weight similarity fusion with an edge-evidence-driven graph pipeline. The system first extracts global embeddings, optionally augments them with local feature reranking, builds a sparse gated graph with per-edge confidence, and then performs clustering with structural post-processing such as large-cluster splitting, small-cluster rescue, and micro-cluster merging. For species with train identities, `v4` can also use prototype-assisted hybrid inference and a learned edge scorer. The main engineering goal is no longer just tuning one global threshold, but controlling graph topology: reducing false bridge edges, avoiding giant components, lowering singleton rate, and preserving small high-purity clusters.

## Task
The practical task is:

- Train or run inference for the four AnimalCLEF species.
- Produce per-species cluster assignments for the test split.
- Aggregate all species outputs into one final submission CSV.
- Diagnose clustering behavior using graph-level debug metrics instead of only final ARI or cluster count.

The codebase currently treats the problem as a graph construction and graph cleanup problem:

- Better edges first.
- Better clustering second.
- Species-specific configuration when one unified policy is no longer effective.

## Main Files

- `train_common_v4.py`
  Core training, validation, clustering, debug logging, and submission logic.
- `train_lynx_v4.py`
  Lynx-specific `v4` configuration.
- `train_salamander_v4.py`
  Salamander-specific `v4` configuration.
- `train_sea_turtle_v4.py`
  SeaTurtle-specific `v4` configuration.
- `train_texas_v4.py`
  Texas pure-discovery baseline.
- `aggregate_v4_submission.py`
  Merges species-level submissions into one final submission file.
- `run_all_v4.sh`
  Runs the species pipelines and aggregates outputs.
- `texas_v4_pseudolabel_refine.py`
  Experimental Texas pseudo-label refinement scaffold.

## Current V4 Pipeline

### 1. Data Split And Embedding Extraction
For species with train identities, the code:

- builds a train/validation split using identity-aware validation clustering logic,
- trains an encoder,
- caches validation embeddings,
- extracts test embeddings for final discovery.

Embedding extraction supports:

- global backbone features,
- query expansion,
- optional horizontal flip TTA for evaluation,
- optional prototype memory for hybrid inference.

Key functions:

- `prepare_discovery_cache_from_dataset(...)`
- `extract_dataset_embeddings(...)`
- `_extract_dataset_embeddings_with_debug(...)`

### 2. Local Reranking
If enabled, sample-sample similarity is refined with local features using:

- `ALIKED + LightGlue`

The local reranker provides:

- local similarity,
- local validity,
- adaptive sample-sample alpha,
- debug statistics about local support.

Key functions:

- `fuse_similarity_with_local_rerank(...)`
- `LocalFeatureReranker`

### 3. Edge Evidence Construction
The central `v4` idea is in `build_edge_evidence(...)`.

Each candidate edge is represented by multiple signals:

- `global_sim`
- `global_strength`
- `global_margin_pair`
- `local_sim`
- `local_strength`
- `local_gate`
- `reciprocal_support`
- `neighbor_overlap`
- `reciprocal_gate`
- `global_only_gate`
- `strong_margin_gate`
- `edge_confidence`
- `keep_mask`

This stage converts a dense similarity matrix into:

- a gated graph,
- an edge confidence matrix,
- structured diagnostics for why an edge was kept or rejected.

### 4. Learned Edge Scorer
For species where it helps, a logistic regression edge scorer can be fit from validation pairs.

Purpose:

- learn a better combination of edge features than fixed manual weights,
- blend learned edge confidence with manual edge confidence.

Current practical status:

- useful on Lynx and SeaTurtle,
- disabled on Salamander,
- disabled on Texas.

Key function:

- `_fit_linear_edge_scorer_from_evidence(...)`

### 5. Graph Gating
After edge evidence is built, graph fusion happens via:

- `fuse_similarity_with_edge_gating(...)`

Important behavior:

- kept edges remain in the graph,
- rejected edges are explicitly suppressed,
- this is intentional graph pruning, not a masking bug.

### 6. Base Clustering
The graph is then clustered with one of:

- `hclust`
- `connected_components`
- `average_link`
- `hdbscan`

In practice:

- Lynx uses `hclust` mainline,
- Salamander currently uses `hclust` mainline,
- SeaTurtle uses `hclust`/`connected_components`,
- Texas uses `average_link`.

Key function:

- `_cluster_from_similarity(...)`

### 7. Large-Cluster Splitting
Oversized clusters are recursively split using graph community detection.

Current implementation:

- Louvain-style splitting on the cluster subgraph,
- iterative splitting until cluster size drops below threshold or max rounds.

Purpose:

- avoid giant merged clusters,
- break graph-connected supercomponents into smaller parts.

Key function:

- `_split_large_clusters(...)`

### 8. Small-Cluster Rescue
Small clusters or singletons can be attached to nearby small or medium clusters under strict constraints.

Current implementation:

- function: `_rescue_small_clusters(...)`
- support currently uses `local_gate` only,
- rescue is constrained by:
  - max source cluster size,
  - max target cluster size,
  - forbidden top-k largest targets,
  - minimum support pair count,
  - minimum distinct supported target members,
  - rescue score threshold,
  - rescue confidence minimum,
  - best-vs-second-best margin.

This stage is designed to:

- reduce singleton explosion,
- avoid feeding giant clusters,
- avoid one-edge misattachments.

### 9. Micro-Cluster Merge
After splitting and rescue, the pipeline can optionally merge compatible micro-clusters.

Current implementation:

- `_merge_micro_clusters_average_link(...)`

Purpose:

- reconnect fragmented but high-confidence tiny clusters,
- do so more conservatively than raw sample-level linkage.

### 10. Prototype-Assisted Hybrid Route
For species with train identities, `v4` can use a hybrid route at test time:

- high-confidence prototype attach first,
- graph clustering on residual samples,
- optional prototype rescue of small residual clusters.

Current implementation:

- `hybrid_prototype_route`
- prototype thresholds and margins are species-specific.

Observed behavior:

- important for Lynx,
- weak for Salamander,
- useful for SeaTurtle,
- not used for Texas.

## Current Species Strategies

### Lynx
Current direction:

- keep learned scorer enabled,
- keep hybrid prototype route enabled,
- use conservative small-cluster rescue,
- focus on suppressing weak reciprocal-driven bridges,
- do not use a hard `local=0` veto.

Observed recurring issue:

- bottom-layer graph still tends to contain a large connected component,
- even when final largest output cluster looks acceptable.

### Salamander
Current direction:

- learned edge scorer disabled,
- rescue and micro-cluster merge used to reduce over-fragmentation,
- HFlip TTA treated as optional and low-priority,
- local and reciprocal cues are much noisier than in Lynx.

Observed recurring issue:

- severe singleton fragmentation,
- reciprocal evidence often behaves poorly,
- prototype route does not rescue many samples.

### SeaTurtle
Current direction:

- keep the currently healthy configuration stable,
- do not over-edit a pipeline that already produces good graph health.

Observed status:

- best structured baseline among the four species,
- low giant component ratio,
- low largest cluster ratio,
- no urgent architectural changes required.

### Texas
Current direction:

- pure discovery baseline,
- `average_link`,
- no prototype route,
- no learned scorer.

Observed status:

- final clusters can look good even when the threshold graph itself is very connected,
- useful as a discovery-only experiment bed,
- useful for testing pseudo-label refinement workflows.

## Debug Philosophy
`v4` relies on graph diagnostics, not only final score summaries.

Current debug outputs include:

- edge keep ratios,
- reciprocal and local gate ratios,
- degree statistics,
- giant component diagnostics,
- boundary edge composition,
- bucket breakdowns such as:
  - `recip_only`
  - `recip_no_local`
  - `recip_local`
  - `local_only`
  - `global_only`
  - `highdeg`
  - `boundary`
- prototype attach statistics,
- HFlip TTA statistics,
- small rescue statistics and rejection reasons,
- large split statistics,
- micro-merge statistics.

The practical purpose of these logs is:

- identify what kind of edges create giant components,
- determine whether a rescue stage is too strict or too loose,
- decide whether a change helped graph health or only changed surface metrics.

## Current Training And Inference Flow

For species with training data:

1. Train model across LR grid.
2. Pick best checkpoint from validation discovery metrics.
3. Tune discovery parameters on validation:
   - backend
   - `qe_k`
   - `eps`
4. Run final test inference.
5. Export submission CSV.
6. Optionally export large test clusters as folders.

For Texas:

1. Skip normal supervised training path.
2. Run pure discovery inference.
3. Optionally run pseudo-label refinement as an experimental path.

## Current Submission Flow

Per-species submission files:

- `submission_LynxID2025_pure_discovery.csv`
- `submission_SalamanderID2025_pure_discovery.csv`
- `submission_SeaTurtleID2022_pure_discovery.csv`
- `submission_TexasHornedLizards_pure_discovery.csv`

Final merged submission:

- generated by `aggregate_v4_submission.py`

Runner:

- `run_all_v4.sh`

## What The Code Is Trying To Optimize
The `v4` code is not merely chasing one validation ARI number. It is trying to jointly control:

- `ARI_all`
- `singleton_ratio`
- `largest_cluster_ratio`
- `giant_component_ratio`
- cluster count stability
- edge precision by bucket
- whether rescue stages are helping or feeding bad graph structure

## Known Open Problems

### Lynx
- `recip_only` edges still contribute too much to graph growth.
- Large connected components remain present in the threshold graph.
- Rescue can be too strict and may fail to reduce singleton count.

### Salamander
- Strong tendency to over-fragment.
- Prototype route is weak.
- Learned scorer is unstable.
- Rescue policy likely matters more than TTA.

### Texas
- Final clustering can be fine while graph health looks poor.
- Pure discovery metrics and graph diagnostics do not always align.

## Current Engineering Position
This repository is now beyond the stage where one global hyperparameter tweak is expected to improve all species at once. The current design is explicitly species-aware:

- freeze stable species,
- isolate brittle species,
- move from global tuning to graph-structure diagnosis,
- only introduce new complexity when logs justify it.

That is the current `v4` state.
