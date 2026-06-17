# Final Major Upgrade Summary

Date: 2026-04-25

Baseline reference:
- current best full submission: `0.40539`
- file: `runs/candidates/lynx_louvainsplit_mid_excltop5/submission_lynx_louvainsplit_mid_excltop5.csv`

## 1. Lynx PairMatchNet

Implementation:
- model: [models/lynx_pairmatch_net.py](/root/autodl-tmp/wild/models/lynx_pairmatch_net.py)
- train: [train_lynx_pairmatch_v1.py](/root/autodl-tmp/wild/train_lynx_pairmatch_v1.py)
- infer: [infer_lynx_pairmatch.py](/root/autodl-tmp/wild/infer_lynx_pairmatch.py)

Best training run:
- run dir: `runs/lynx_pairmatch_v1_headonly/20260425_043353`
- summary: `runs/lynx_pairmatch_v1_headonly/20260425_043353/lynx_pairmatch_summary.json`
- held-out metrics:
  - `pair_auroc = 0.53558`
  - `pair_ap = 0.50469`
  - `pair_accuracy = 0.54162`
- baseline reference from previous Lynx pair-classifier archive:
  - held-out ARI reference: `0.33196`

Adjustments performed:
- fast scout with random negatives:
  - `pair_auroc = 0.51140`
- second run with `head_only`, longer training, no symmetry:
  - `pair_auroc = 0.53558`
  - this is better than the first run, but still weak

Test inference:
- pure submission: `runs/lynx_pairmatch_v1_headonly/20260425_043353/infer_test_cached/submission_LynxID2025_pairmatch.csv`
- merged full submission: `runs/lynx_pairmatch_v1_headonly/20260425_043353/infer_test_cached/submission_lynx_pairmatch_full.csv`
- inference summary:
  - `cluster_count = 946`
  - `singleton_ratio = 1.0`
  - `largest_cluster_ratio = 0.00106`

Offline structure comparison vs best `0.40539` Lynx baseline:
- score log: `runs/lynx_pairmatch_v1_headonly/20260425_043353/infer_test_cached/lynx_score.log`
- key deltas:
  - `nearest_other_centroid_sim_mean: +0.06134`
  - `high_bridge_cluster_ratio_sim080: +0.04577`
  - `prototype_attachment_stability_both: +0.16068` absolute to `1.0`, but this is an artifact of all-singleton collapse
  - `singleton_ratio: +0.68710`
  - `largest_ratio: -0.09514`
  - practical interpretation: no valid graph edges survived, so the model collapsed into pure singletons and is not submission-worthy

Conclusion:
- this line is implemented end-to-end and produces a submission file, but current pair model quality is far below what is needed
- root cause is not post-processing anymore; the pair scorer itself is still too weak

v2 cache-based upgrade:
- train: [train_lynx_pairmatch_v2_cache.py](/root/autodl-tmp/wild/train_lynx_pairmatch_v2_cache.py)
- best checkpoint: `runs/lynx_pairmatch_v2_cache_fast/20260425_061540/lynx_pairmatch_v2_best.pth`
- held-out pair metrics:
  - `pair_auroc = 0.80637`
  - `pair_ap = 0.24423`
- recommended test candidate:
  - pure submission: `runs/lynx_pairmatch_v2_cache_fast/20260425_061540/candidate_final_search/thr055_topk4_asym_louvain/submission_LynxID2025_pairmatch_v2_thr055_topk4_asym_louvain.csv`
  - merged full submission: `runs/lynx_pairmatch_v2_cache_fast/20260425_061540/candidate_final_search/thr055_topk4_asym_louvain/submission_lynx_pairmatch_v2_thr055_topk4_asym_louvain_full.csv`
  - Kaggle public score: `0.31934`
  - test structure:
    - `singleton_ratio = 0.64789`
    - `largest_cluster_ratio = 0.13636`
  - embedding-structure deltas vs best baseline:
    - `nearest_other_centroid_sim_mean: +0.00099`
    - `high_bridge_cluster_ratio_sim080: +0.03793`
    - `prototype_attachment_stability_both: -0.38901`
- interpretation:
  - this candidate finally satisfies the user's structural guardrails on test
  - compared with the old `0.40539` baseline, it is much more connected, but the online score still fell sharply, so this is not a viable submission target
  - among the tested v2 graph settings, this is the best public score so far, but still not competitive with the historical mainline

Targeted repair on top of `0.40539`:
- script: [build_lynx_pairmatch_v2_fix_on_40539.py](/root/autodl-tmp/wild/build_lynx_pairmatch_v2_fix_on_40539.py)
- candidate dir: `runs/candidates/lynx_pairmatch_v2_fix_on_40539`
- selected full submission: `runs/candidates/lynx_pairmatch_v2_fix_on_40539/submission_mix_fix.csv`
- selected search summary: `runs/candidates/lynx_pairmatch_v2_fix_on_40539/summary.json`
- actual scope:
  - `13` changed Lynx rows
  - `6` split operations on weak members from risky clusters
  - `3` high-score singleton/tiny-cluster merges
- surrogate result:
  - `pred_delta_vs_best = -0.00109`
  - `pred_delta_std = 0.00105`
- offline Lynx structure vs `0.40539`:
  - `nearest_other_centroid_sim_mean: +0.00221`
  - `high_bridge_cluster_ratio_sim080: -0.00132`
  - `largest_ratio: -0.00211`
  - `prototype_attachment_stability_both: +0.01163`
- interpretation:
  - local repair is stable and low-risk
  - but even the best conservative repair did not achieve positive surrogate delta
  - this means `PairMatchNet v2` is currently useful as a diagnostic weak signal, not yet as a submit-ready repair engine

Adaptive graph reconstruction from frozen `PairMatchNet v2`:
- archive: [20260425_Lynx_adaptive_graph_from_pairmatch归档.md](/root/autodl-tmp/wild/20260425_Lynx_adaptive_graph_from_pairmatch归档.md)
- script: [lynx_adaptive_graph_from_pairmatch.py](/root/autodl-tmp/wild/lynx_adaptive_graph_from_pairmatch.py)
- candidate dir: `runs/candidates/lynx_pairmatch_adaptive`
- selected full submission: `runs/candidates/lynx_pairmatch_adaptive/submission_mix_fix.csv`
- selected summary: `runs/candidates/lynx_pairmatch_adaptive/summary.json`
- official offline eval: `runs/candidates/lynx_pairmatch_adaptive/lynx_eval.json`
- final result:
  - `changed_rows = 516`
  - `singleton_ratio = 0.31078`
  - `largest_ratio = 0.06660`
  - `pred_delta_vs_best = -0.04593`
  - `nearest_other_centroid_sim_mean = +0.01735`
  - `high_bridge_cluster_ratio_sim080 = -0.01436`
- interpretation:
  - the new adaptive graph did fix the previous all-singleton / giant-collapse failure modes
  - but it still pushed Lynx into a more fragmented regime than the `0.40539` baseline
  - surrogate and official offline structure both say this candidate should not be submitted

## 2. Submission Meta-Surrogate

Implementation:
- dataset build: [scripts/build_submission_meta_dataset.py](/root/autodl-tmp/wild/scripts/build_submission_meta_dataset.py)
- train: [train_submission_surrogate_meta.py](/root/autodl-tmp/wild/train_submission_surrogate_meta.py)

Artifacts:
- dataset: `runs/submission_meta_dataset.csv`
- model: `runs/submission_surrogate_meta.pkl`
- summary: `runs/submission_surrogate_meta.json`

Training set:
- `15` scored submissions
- includes `0.38421`, `0.40486`, `0.40497`, `0.40499`, `0.40539`

Leave-one-submission-out results:
- `Spearman rho = 0.71135`
- `MAE = 0.01062`

Recent backtest examples:
- `submission_lynx_louvainsplit_mid_excltop5.csv`:
  - true delta vs best: `0.00000`
  - predicted delta: `-0.02613`
- `submission_lynx_louvainsplit_teacher_b4_t28_top10best.csv`:
  - true delta: `-0.00040`
  - predicted delta: `-0.00043`
- `submission_lynx_pairclassifier_teacher_b2_t25_top01.csv`:
  - true delta: `-0.00042`
  - predicted delta: `-0.00044`

Conclusion:
- this line is the only one that is already practically usable
- it is good enough to rank or reject candidate submissions before spending a Kaggle slot
- it still underestimates the absolute best point, so it should be used as a ranker, not as a literal score oracle

## 3. Salamander GeoAlign

Implementation:
- model: [models/salamander_geoalign.py](/root/autodl-tmp/wild/models/salamander_geoalign.py)
- train/infer: [train_salamander_v5_geoalign.py](/root/autodl-tmp/wild/train_salamander_v5_geoalign.py)
- SAM2-preprocessed root reused: `animal-clef-2026-sam2`

Best runnable smoke run:
- run dir: `runs/salamander_v5_geoalign/20260425_044821`
- summary: `runs/salamander_v5_geoalign/20260425_044821/salamander_geoalign_summary.json`
- settings:
  - `epochs=1`
  - `batch_size=1`
  - `max_train_batches=24`
  - `max_val_batches=12`

Validation results:
- `raw_id_acc = 0.0`
- `fused_id_acc = 0.0`
- `raw_pair_cos_mean = 0.97371`
- `warp_pair_cos_mean = 0.93590`
- `warp_minus_raw_cos = -0.03781`

Interpretation:
- warp branch made same-ID similarity worse, not better
- this means the current TPS/landmark head has not learned useful geometric alignment yet

Test inference:
- pure submission: `runs/salamander_v5_geoalign/20260425_044821/submission_SalamanderID2025_geoalign.csv`
- merged full submission: `runs/salamander_v5_geoalign/20260425_044821/submission_salamander_geoalign_full.csv`
- test summary:
  - `test_cluster_count = 1`
  - `test_singleton_ratio = 0.0`
  - `test_largest_cluster_ratio = 1.0`

Scoring status:
- `score_salamander_test_candidate.py` was started against a valid Salamander checkpoint source, but runtime was too long to complete in the same pass after the new training/inference run
- current direct structural summary is already enough to conclude this version is unusable: it collapsed the entire Salamander test set into one giant cluster

Conclusion:
- the GeoAlign line is implemented end-to-end and produces submission files
- current learning setup is not yet viable; the landmark/TPS branch needs stronger supervision or staged pretraining

Geomask fallback:
- script: [train_salamander_v5_geomask.py](/root/autodl-tmp/wild/train_salamander_v5_geomask.py)
- run dir: `runs/salamander_v5_geomask/20260425_071501`
- initialization:
  - 5-channel `MegaDescriptor-L-384`
  - first conv expanded from RGB checkpoint with zero-init on the extra `mask/dist` channels
  - only first conv, projection, and classifier were trained
- scout validation:
  - `val_id_acc = 0.75`
  - `val_same_id_cos = 0.39833`
- full Salamander pure clustering result:
  - file: `runs/salamander_v5_geomask/20260425_071501/submission_SalamanderID2025_geomask.csv`
  - `test_cluster_count = 31`
  - `test_singleton_ratio = 0.74194`
  - `test_largest_cluster_ratio = 0.81277`
  - practical interpretation: full replacement is unusable
- conservative mixed fix on top of `0.40539`:
  - file: `runs/salamander_v5_geomask/20260425_071501/submission_mix_geomask_fix.csv`
  - only `4` Salamander singleton attachments were applied
  - surrogate result:
    - `pred_delta_vs_best = -0.00022`
    - `pred_delta_std = 0.00005`
  - Salamander embedding-aware deltas vs baseline:
    - `singleton_ratio: -0.00581`
    - `largest_ratio: +0.00000`
    - `member_own_cluster_top1_ratio_both: -0.00290`
    - `cluster_confidence_mean: -0.00091`
- interpretation:
  - the geomask input can produce plausible local attachments
  - but the current evidence is still too weak to justify a submission

## Overall Priority

1. `Submission Meta-Surrogate`
- keep and use immediately for candidate ranking

2. `Conservative Hybrid Repairs`
- both new mixed candidates are low-risk but still negative under the surrogate
- this is the correct short-term operating mode, but it has not yet produced a positive candidate

3. `Future Research`
- `Lynx PairMatchNet`: improve score calibration / precision-recall, not just AUC
- `Salamander`: keep only the geomask-style preprocessing idea; do not continue end-to-end GeoAlign for this competition cycle

## Recommended Next Submission

Current recommendation:
- keep `runs/candidates/lynx_louvainsplit_mid_excltop5/submission_lynx_louvainsplit_mid_excltop5.csv` as the online mainline
- keep `runs/submission_surrogate_meta.pkl` for candidate ranking
- do not submit either `runs/candidates/lynx_pairmatch_v2_fix_on_40539/submission_mix_fix.csv` or `runs/salamander_v5_geomask/20260425_071501/submission_mix_geomask_fix.csv`
- after this round of architecture landing plus hybrid repair, there is still no candidate that is both better than `0.40539` and risk-controlled enough to recommend for Kaggle

## Final Calibrated Repair

Status:
- `FAILED`

Implementation:
- script: [lynx_calibrated_repair.py](/root/autodl-tmp/wild/lynx_calibrated_repair.py)
- calibrator: `runs/lynx_pairmatch_v2_calibrator.pkl`
- candidate dir: `runs/candidates/lynx_calibrated_repair`
- final submission: `runs/candidates/lynx_calibrated_repair/submission_mix_final.csv`
- score eval: `runs/candidates/lynx_calibrated_repair/lynx_eval.json`

Calibration setup:
- frozen checkpoint: `runs/lynx_pairmatch_v2_cache_fast/20260425_061540/lynx_pairmatch_v2_best.pth`
- isotonic calibration pairs:
  - `positive_count = 2000`
  - `negative_count = 2000`
  - total `4000`

Pure calibrated Lynx clustering:
- `cluster_count = 182`
- `singleton_ratio = 0.54945`
- `largest_ratio = 0.09619`

Final minimal repair:
- selected new merged small clusters: `9`
- changed Lynx rows: `29`
- selected clusters file: `runs/candidates/lynx_calibrated_repair/selected_small_clusters.csv`

Surrogate verdict:
- `pred_delta_vs_best = -0.00136`
- `pred_delta_std = 0.00130`
- rule outcome: negative delta, so this experiment is `FAILED`

Official offline Lynx structure vs `0.40539` baseline:
- `singleton_ratio: -0.00846`
- `largest_ratio: +0.00000`
- `nearest_other_centroid_sim_mean: +0.00465`
- `high_bridge_cluster_ratio_sim080: +0.00816`
- `prototype_attachment_stability_both: -0.00423`

Final conclusion:
- calibrated scores did make it possible to build a conservative pure Lynx clustering and extract a `<= 30` row repair candidate
- but the final mixed submission still has negative surrogate delta
- therefore this final experiment is `FAILED`
- the project remains frozen at `0.40539`

## Post-Freeze Update: Salamander Breakthrough And Texas Probe

Status:
- current best public score is now `0.41406`

Best submission:
- `runs/candidates/salamander_learned_component_repair/submission_salamander_learned_component_repair.csv`

Key result:
- Salamander learned component repair improved the previous `0.40539` best by `+0.00867`
- it changed `72` Salamander rows
- singleton ratio improved from `0.69086` to `0.65602`
- largest Salamander cluster size stayed unchanged at `6`

Lynx follow-up:
- candidate: `runs/candidates/lynx_learned_component_verifier_on_41406/submission_lynx_learned_component_verifier_on_41406.csv`
- public score: `0.41161`
- conclusion: applying the same learned component verifier idea to Lynx did not transfer; keep Lynx from the `0.41406` chassis unchanged

Texas consensus repair:
- script: `codex_upgrades_final/build_texas_consensus_repair.py`
- report: `codex_upgrades_final/TEXAS_CONSENSUS_REPAIR_REPORT.md`
- submitted candidate: `runs/candidates/texas_consensus_repair/submission_texas_seed_extend_on_41406.csv`
- public score: `0.39299`

Texas result:
- base Texas in `0.41406`: `235` clusters, singleton image ratio `0.77372`
- v4 Texas proposal: `108` clusters, singleton image ratio `0.06204`
- submitted `seed_extend`: changed `104` Texas rows, `199` clusters, singleton image ratio `0.61314`
- even this restricted merge dropped heavily from `0.41406` to `0.39299`

Updated conclusion:
- the current Texas solution looks visually over-fragmented, but online scoring strongly penalizes the v4-style merges
- do not submit more aggressive Texas v4 replacements
- current best remains `runs/candidates/salamander_learned_component_repair/submission_salamander_learned_component_repair.csv` with public score `0.41406`

## Texas Unsupervised Consistency Verifier

Status:
- implemented and evaluated offline
- not submitted

Implementation:
- script: `codex_upgrades_final/texas_unsup_consistency_verifier.py`
- report: `codex_upgrades_final/TEXAS_UNSUP_CONSISTENCY_VERIFIER_REPORT.md`
- output dir: `runs/candidates/texas_unsup_consistency/`

Method:
- frozen miewid-msv3 features
- frozen MegaDescriptor-L-384 features
- full / hflip / center crop / center crop hflip views for each backbone
- candidate pairs are accepted only with cross-backbone nearest-neighbor consistency
- components are capped at size `<= 4`
- no component may merge two existing non-singleton Texas baseline clusters

Best offline candidates:
- `runs/candidates/texas_unsup_consistency/submission_texas_unsup_balanced_on_41406.csv`
  - changed Texas rows: `20`
  - Texas clusters: `227`
  - singleton image ratio: `0.71533`
  - surrogate predicted score: `0.415915`
- `runs/candidates/texas_unsup_consistency/submission_texas_unsup_singleton_only_on_41406.csv`
  - changed Texas rows: `27`
  - Texas clusters: `220`
  - singleton image ratio: `0.67518`
  - surrogate predicted score: `0.415154`

Debug artifacts:
- `runs/candidates/texas_unsup_consistency/all_candidate_pairs.csv`
- `runs/candidates/texas_unsup_consistency/surrogate_ranking.csv`
- `runs/candidates/texas_unsup_consistency/contact_sheets/balanced_components.jpg`
- `runs/candidates/texas_unsup_consistency/contact_sheets/singleton_only_components.jpg`

Texas decision:
- this is methodologically better than v4 bulk merge
- but given the public `0.39299` failure from the previous 104-row Texas merge, these candidates should not be submitted automatically
- submit only after manual visual inspection of the contact sheets

Texas foreground update:
- concern: Texas background/hand/paper context can dominate frozen features because no Texas training labels exist
- implemented foreground-biased views in `codex_upgrades_final/texas_unsup_consistency_verifier.py`
- foreground mode uses fast central body ellipse:
  - `fg_gray`: gray out border/background
  - `fg_crop`: crop central body region
- candidate selection now requires foreground support from both miewid and MegaDescriptor

Best foreground-aware Texas candidates:
- `runs/candidates/texas_unsup_consistency/submission_texas_unsup_singleton_only_on_41406.csv`
  - changed rows: `24`
  - singleton ratio: `0.68613`
  - surrogate predicted score: `0.415516`
  - contact sheet: `runs/candidates/texas_unsup_consistency/contact_sheets/singleton_only_fg_components.jpg`
- `runs/candidates/texas_unsup_consistency/submission_texas_unsup_balanced_on_41406.csv`
  - changed rows: `23`
  - singleton ratio: `0.69708`
  - surrogate predicted score: `0.415328`
  - contact sheet: `runs/candidates/texas_unsup_consistency/contact_sheets/balanced_fg_components.jpg`

Updated Texas recommendation:
- do not submit greedy variants
- if submitting a Texas probe, prefer `singleton_only` because it only merges singleton-derived components and avoids attaching to existing non-singleton baseline clusters
- still treat it as risky; Texas public score has already shown high sensitivity to wrong merges

Texas foreground submission result:
- submitted: `runs/candidates/texas_unsup_consistency/submission_texas_unsup_singleton_only_on_41406.csv`
- public score: `0.40950`
- delta vs current best `0.41406`: `-0.00456`

Updated Texas conclusion:
- foreground-biased singleton-only merge is safer than v4 bulk merge (`0.40950` vs `0.39299`)
- but it still loses to the fragmented Texas baseline inside `0.41406`
- do not submit larger Texas merge variants
- Texas likely needs a substantially stronger verifier than frozen-feature foreground agreement before further merges are worth testing

## Salamander Learned Repair v2

Status:
- implemented and evaluated offline
- no submission recommended

Implementation:
- script: `codex_upgrades_final/salamander_learned_repair_v2_selector.py`
- report: `codex_upgrades_final/SALAMANDER_LEARNED_REPAIR_V2_REPORT.md`
- output dir: `runs/candidates/salamander_learned_component_repair_v2/`

Approach:
- use current `0.41406` as base
- exclude the 72 Salamander nodes already repaired by v1
- reuse v1 `test_components_scored.csv` and `test_edges_scored.csv`
- test component-level and pair-level incremental selectors
- forbid large clusters and forbid merging two existing multi-member clusters

Main result:
- v1 already consumed almost all high-confidence component candidates
- remaining component verifier probabilities are near zero
- pair-level selectors can create 14-60 row changes, but structure metrics degrade as soon as changes become meaningful

## Texas Upstream TTA Probe

Status:
- implemented and evaluated offline
- no submission recommended

Implementation:
- runner: `codex_upgrades_final/texas_upstream_tta_runner.py`
- report: `codex_upgrades_final/TEXAS_UPSTREAM_TTA_REPORT.md`
- output dir: `runs/candidates/texas_upstream_tta/`

Method:
- wrap the frozen Texas `miewid` encoder with multi-view consistency:
  - full
  - hflip
  - centered crop
  - crop + hflip
- run the existing Texas one-round TTA chain on top of those multi-view embeddings
- attempt both:
  - full Texas replacement
  - selective pseudo-label repair

Observed result:
- full replacements changed all `274` Texas rows
- surrogate predicted scores stayed below the current best chassis `0.41521`
- no selective pseudo-label components were produced, even after lowering `tta_min_confidence` to `0.50`
- representative predicted scores:
  - `mv4_strict_full`: `0.39121`
  - `mv6_balanced_full`: `0.39379`
  - `mv4_headonly_full`: `0.39121`
  - low-confidence probe `mv6` full: `0.39327`

Conclusion:
- Texas still does not expose enough stable upstream evidence for a safe gain
- the full TTA partition is too coarse to use directly
- do not submit Texas full replacements from this probe

Best evaluated candidates:
- `strict_add40`
  - path: `runs/candidates/salamander_learned_component_repair_v2/submission_salamander_v2_strict_add40_on_41406.csv`
  - changed rows: `2`
  - confidence delta: `+0.000035`
  - margin delta: `+0.000163`
  - too small to submit
- `pair_b65_m180`
  - path: `runs/candidates/salamander_learned_component_repair_v2/submission_salamander_v2_pair_b65_m180_on_41406.csv`
  - changed rows: `14`
  - confidence delta: `-0.004747`
  - margin delta: `-0.005031`
  - not recommended
- 59-60 row pair-greedy candidates reduce singleton ratio but degrade confidence/margin strongly and surrogate falls below the current best

Updated Salamander conclusion:
- do not loosen v1 learned repair with the existing scored tables
- further improvement needs new upstream evidence, e.g. foreground/body-cropped proposals or larger top-k non-rigid texture matching, then retrain verifier with hard negatives from v2 failures

## Salamander Yellow-Pattern Upstream Repair

Status:
- implemented and evaluated offline
- no automatic submission made

Implementation:
- script: `codex_upgrades_final/salamander_yellow_pattern_repair.py`
- report: `codex_upgrades_final/SALAMANDER_YELLOW_PATTERN_REPAIR_REPORT.md`
- output dir: `runs/candidates/salamander_yellow_pattern_repair/`

New evidence source:
- detect yellow/orange spot mask
- extract `yellow_crop`, `yellow_only`, and `yellow_crop_gray` views
- use MegaDescriptor-L-384 on those views
- combine yellow-pattern similarity with the v1 full-image feature anchor

Initial result:
- 40-70 row yellow variants were too aggressive
- they reduce singleton ratio but degrade `cluster_confidence_mean` and `cluster_margin_mean`

Best truncated candidate:
- path: `runs/candidates/salamander_yellow_pattern_repair/submission_salamander_yellow_strict_top12_on_41406.csv`
- changed rows: `12`
- clusters: `552`
- singleton ratio: `0.644412`
- surrogate predicted score: `0.417211`
- confidence delta: `-0.000872`
- margin delta: `+0.000010`
- contact sheet: `runs/candidates/salamander_yellow_pattern_repair/contact_sheets/strict_top12.jpg`

Updated recommendation:
- do not submit the 40-70 row yellow variants
- `strict_top12` is the only plausible low-risk yellow-pattern probe
- this is the strongest new upstream direction found after v1 because it produces genuinely new evidence rather than loosening old component scores

Yellow-pattern submission result:
- submitted: `runs/candidates/salamander_yellow_pattern_repair/submission_salamander_yellow_strict_top12_on_41406.csv`
- public score: `0.41314`
- delta vs current best `0.41406`: `-0.00092`

Updated yellow-pattern conclusion:
- yellow-pattern features are useful as an upstream signal but are not reliable enough for direct threshold-based merging
- do not submit larger yellow variants
- if continued, yellow features should be added to a retrained verifier with hard negatives rather than used as direct components

## Salamander Yellow Hard-Negative Verifier

Status:
- implemented and debugged offline
- no submission recommended

Implementation:
- scripts:
  - `codex_upgrades_final/salamander_yellow_hardneg_verifier.py`
  - `codex_upgrades_final/salamander_yellow_precision_probe.py`
- report:
  - `codex_upgrades_final/SALAMANDER_YELLOW_HARDNEG_VERIFIER_REPORT.md`
- output dirs:
  - `runs/candidates/salamander_yellow_hardneg_verifier/`
  - `runs/candidates/salamander_yellow_precision_probe/`

What changed:
- expanded yellow-local features to train/val/test
- retrained the Salamander pair verifier with yellow-local similarity features
- added hard-negative weighting based on high-yellow/high-sim negative pairs
- switched from bridge components to precision-first pair-only repair probes

Main debug result:
- v1 pair verifier: val AP `0.73743`, val AUC `0.85784`
- yellow hard-negative verifier: val AP `0.73401`, val AUC `0.85865`
- the pair model did not materially improve precision-recall

Important validation finding:
- raw labeled validation pairs can reach purity `1.0` under strict yellow-aware thresholds
- but these thresholds still degrade test-aware structure metrics when applied as incremental repairs on top of `0.41406`

Best precision probes:
- `runs/candidates/salamander_yellow_precision_probe/submission_salamander_yellow_precision_r01_mp0.75_ml0.50_fs0.50_on_41406.csv`
  - changed rows: `18`
  - singleton ratio: `0.65602 -> 0.64731`
  - confidence delta: `-0.00319`
  - margin delta: `-0.00393`
  - own-cluster-top1-both delta: `-0.00145`
- `runs/candidates/salamander_yellow_precision_probe/submission_salamander_yellow_precision_r02_mp0.65_ml0.50_fs0.50_on_41406.csv`
  - changed rows: `24`
  - singleton ratio: `0.65602 -> 0.64151`
  - confidence delta: `-0.00613`
  - margin delta: `-0.00712`
  - own-cluster-top1-both delta: `-0.00145`

Updated conclusion:
- yellow-local similarity is real, but still not precise enough to drive safe direct Salamander merges
- even val-perfect pair rules do not survive as test-time incremental repairs
- do not submit any candidate from this hard-negative/precision-probe line

## Salamander Cluster808 Refine

Status:
- implemented, submitted, and improved leaderboard score

Implementation:
- local-delta expansion script:
  - `codex_upgrades_final/salamander_batch_local_delta.py`
- targeted refinement report:
  - `codex_upgrades_final/SALAMANDER_CLUSTER808_REFINE_REPORT.md`
- output dir:
  - `runs/candidates/salamander_cluster808_refine/`

What changed:
- expanded the local-delta positive pool to `36` Salamander pairs
- found that the strongest `28`-row combo was being hurt by an over-aggressive double rewire on donor cluster `cluster_SalamanderID2025_808`
- replaced global combo selection with a targeted search that held the other good repairs fixed and enumerated only the two `cluster_808` donor sides

Key debug result:
- original strong combo:
  - changed rows: `28`
  - confidence delta: `+0.002419`
  - margin delta: `+0.003153`
  - singleton delta: `-0.002903`
- refined best variant:
  - path: `runs/candidates/salamander_cluster808_refine/submission_salamander_cluster808_refine_best_on_41406.csv`
  - changed rows: `26`
  - confidence delta: `+0.003271`
  - margin delta: `+0.004128`
  - own-cluster-top1 delta: `0`
  - member top1 p50 delta: `+0.013872`
  - singleton delta: `0`
- structural interpretation relative to the `0.41406` base:
  - cluster count unchanged
  - singleton count unchanged
  - this is a cleaner local re-pairing, not a singleton-reduction merge

Submission result:
- submitted: `runs/candidates/salamander_cluster808_refine/submission_salamander_cluster808_refine_best_on_41406.csv`
- public score: `0.41442`

Updated global best:
- current best public score is now `0.41442`

## Lynx Neighborhood Batch Delta

Status:
- implemented, submitted, and improved leaderboard score

Implementation:
- neighborhood batch search:
  - `codex_upgrades_final/lynx_neighborhood_batch_delta.py`
- report:
  - `codex_upgrades_final/LYNX_NEIGHBORHOOD_BATCH_DELTA_REPORT.md`
- output dir:
  - `runs/candidates/lynx_neighborhood_batch_delta_loosegen/`

What changed:
- moved from single-op / tiny component edits to neighborhood-level Lynx proposals
- anchored on current best Lynx clusters of size `2-6`
- expanded the Lynx source pool to `54` historical candidate lines
- allowed local supported subsets from larger base clusters
- generated and scored `4-6` row local rewire proposals, then combined them under the existing test-aware local-delta framework

Key offline result:
- proposal pool: `56`
- positive proposals: `31`
- first strong 30+ row Lynx candidates in this line
- best 31-row candidate:
  - `runs/candidates/lynx_neighborhood_batch_delta_loosegen/submission_combo_025.csv`
  - changed rows: `31`
  - singleton delta: `-0.008457`
  - confidence delta: `+0.004603`
  - margin delta: `+0.009554`
  - nearest-other delta: `-0.004951`
  - high-bridge080 delta: `-0.002550`

Submission result:
- submitted: `runs/candidates/lynx_neighborhood_batch_delta_loosegen/submission_combo_025.csv`
- public score: `0.41521`

Updated global best:
- current best public score is now `0.41521`
