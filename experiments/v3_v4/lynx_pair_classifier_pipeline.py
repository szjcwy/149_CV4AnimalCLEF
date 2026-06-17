"""Lynx pair-classifier pipeline using multiple encoder views plus patch descriptors.

This script trains a supervised same/different pair classifier on the train split,
then builds a candidate graph on the held-out validation split and searches graph
threshold/backend combinations for the best ARI.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from local_rerank_v3 import LocalFeatureReranker
from train_common_v3_new import (
    IdentityLabelEncoder,
    adjusted_rand_score,
    build_record_image_preprocess,
    get_encoder_config_for_name,
    seed_everything,
)
from train_common_v4 import (
    _build_runtime_transform,
    _cluster_from_similarity,
    _create_encoder_bundle,
    _ensure_lazy_projection,
    _extract_dataset_embeddings_with_debug,
    add_common_args,
    split_train_cluster_val,
)
from wildlife_datasets.datasets import AnimalCLEF2026


DEFAULT_BASE_RUNS = [
    "runs/lynx_v4_partaware_full_20260423/20260423_224831",
    "runs/lynx_v4_gentle_sup015_20260423/20260423_020202",
    "runs/lynx_v4_flankpatch_consistency_full_20260424_bs8/20260424_002750",
]


def _load_args_from_run(run_dir: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args([])
    cfg_path = os.path.join(run_dir, "run_config.json")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    for key, value in cfg.items():
        setattr(args, key, value)
    return args


def _load_encoder_from_run(run_dir: str, dataset_name: str, device: str) -> Tuple[torch.nn.Module, argparse.Namespace, int, Tuple[float, ...], Tuple[float, ...], Any]:
    run_args = _load_args_from_run(run_dir)
    backbone_variant = str(getattr(run_args, "encoder_backbone", "auto"))
    model_input_size, model_preprocess = get_encoder_config_for_name(dataset_name, backbone_variant=backbone_variant)
    runtime_input_size = int(model_input_size or getattr(run_args, "input_size", 512))
    runtime_mean = tuple(float(x) for x in model_preprocess.get("mean", (0.485, 0.456, 0.406)))
    runtime_std = tuple(float(x) for x in model_preprocess.get("std", (0.229, 0.224, 0.225)))
    stripe_parts = [int(x) for x in str(getattr(run_args, "salamander_stripe_parts", "2,3,4")).split(",") if str(x).strip()]
    encoder, encoder_input_size, _ = _create_encoder_bundle(
        dataset_name,
        embedding_dim=int(getattr(run_args, "embedding_dim")),
        device="cpu",
        gem_p=float(getattr(run_args, "gem_p")),
        backbone_variant=backbone_variant,
        salamander_multibranch=bool(getattr(run_args, "salamander_multibranch", False)),
        salamander_aux_attention=bool(getattr(run_args, "salamander_aux_attention", False)),
        salamander_aux_attention_weight=float(getattr(run_args, "salamander_aux_attention_weight", 0.35)),
        salamander_stripe_parts=stripe_parts,
    )
    encoder.to(device)
    _ensure_lazy_projection(encoder, encoder_input_size, device)
    ckpt = os.path.join(run_dir, dataset_name, f"encoder_{dataset_name}_discovery_bestsplit.pth")
    state = torch.load(ckpt, map_location="cpu")
    encoder.load_state_dict(state)
    encoder.eval()
    image_preprocess = build_record_image_preprocess(
        dataset_name,
        canonicalize_orientation=bool(getattr(run_args, "canonicalize_orientation", False)),
        preserve_aspect_ratio=bool(getattr(run_args, "preserve_aspect_ratio", False)),
    )
    return encoder, run_args, runtime_input_size, runtime_mean, runtime_std, image_preprocess


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.clip(norms, 1e-12, None)).astype(np.float32)


def _topk_neighbors(sim: np.ndarray, topk: int) -> List[np.ndarray]:
    n = int(sim.shape[0])
    out: List[np.ndarray] = []
    cand = min(n, int(topk) + 1)
    order = np.argsort(sim, axis=1)[:, -cand:]
    for i in range(n):
        row = [int(j) for j in order[i].tolist() if int(j) != i]
        if len(row) > int(topk):
            row = row[-int(topk):]
        out.append(np.asarray(row, dtype=np.int32))
    return out


def _neighbor_sets(sim: np.ndarray, topk: int) -> List[set]:
    return [set(arr.tolist()) for arr in _topk_neighbors(sim, topk=topk)]


def _pair_candidates_from_neighbors(neighbors: Sequence[Iterable[int]]) -> List[Tuple[int, int]]:
    pairs: set[Tuple[int, int]] = set()
    for i, neigh in enumerate(neighbors):
        for j in neigh:
            ii = int(i)
            jj = int(j)
            if ii == jj:
                continue
            if ii < jj:
                pairs.add((ii, jj))
            else:
                pairs.add((jj, ii))
    return sorted(pairs)


def _compute_patch_descriptors(
    records: Sequence[Mapping[str, Any]],
    *,
    root: str,
    image_size: int,
) -> np.ndarray:
    reranker = LocalFeatureReranker(root=root, device="cpu", backend="lynx_patch_descriptor", image_size=int(image_size))
    descs: List[np.ndarray] = []
    for rec in records:
        desc = np.asarray(reranker._get_patch_descriptor(rec), dtype=np.float32)
        descs.append(desc)
    return _normalize_rows(np.stack(descs, axis=0))


def _orientation_features(rec_a: Mapping[str, Any], rec_b: Mapping[str, Any]) -> Tuple[float, float, float]:
    a = str(rec_a.get("orientation", "") or "").strip().lower()
    b = str(rec_b.get("orientation", "") or "").strip().lower()
    side = {"left", "right"}
    same = float(a != "" and a == b)
    both_side = float(a in side and b in side)
    opposite_side = float(a in side and b in side and a != b)
    return same, both_side, opposite_side


def _make_pair_feature_vector(
    i: int,
    j: int,
    *,
    records: Sequence[Mapping[str, Any]],
    encoder_sims: Mapping[str, np.ndarray],
    encoder_neighbor_sets: Mapping[str, Sequence[set]],
    patch_sim: np.ndarray,
    patch_neighbor_sets: Sequence[set],
    per_view_top1: Mapping[str, np.ndarray],
    per_view_margin: Mapping[str, np.ndarray],
) -> np.ndarray:
    feats: List[float] = []
    for name in sorted(encoder_sims.keys()):
        sim = float(encoder_sims[name][i, j])
        overlap = float(
            len(encoder_neighbor_sets[name][i].intersection(encoder_neighbor_sets[name][j])) /
            max(1, len(encoder_neighbor_sets[name][i].union(encoder_neighbor_sets[name][j])))
        )
        mutual = float(j in encoder_neighbor_sets[name][i] and i in encoder_neighbor_sets[name][j])
        top1_gap = abs(float(per_view_top1[name][i]) - float(per_view_top1[name][j]))
        margin_mean = 0.5 * (float(per_view_margin[name][i]) + float(per_view_margin[name][j]))
        feats.extend([sim, overlap, mutual, top1_gap, margin_mean])
    patch_s = float(patch_sim[i, j])
    patch_overlap = float(
        len(patch_neighbor_sets[i].intersection(patch_neighbor_sets[j])) /
        max(1, len(patch_neighbor_sets[i].union(patch_neighbor_sets[j])))
    )
    patch_mutual = float(j in patch_neighbor_sets[i] and i in patch_neighbor_sets[j])
    orient_same, orient_both_side, orient_opposite = _orientation_features(records[i], records[j])
    feats.extend([
        patch_s,
        patch_overlap,
        patch_mutual,
        orient_same,
        orient_both_side,
        orient_opposite,
        abs(float(np.mean([encoder_sims[name][i, j] for name in sorted(encoder_sims.keys())])) - patch_s),
    ])
    return np.asarray(feats, dtype=np.float32)


def _build_pair_dataset(
    *,
    records: Sequence[Mapping[str, Any]],
    labels: np.ndarray,
    encoder_sims: Mapping[str, np.ndarray],
    patch_sim: np.ndarray,
    topk: int,
    max_same_pairs_per_id: int,
    max_total_pairs: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Mapping[str, Sequence[set]], Sequence[set], Mapping[str, np.ndarray], Mapping[str, np.ndarray]]:
    encoder_neighbor_sets = {name: _neighbor_sets(sim, topk=topk) for name, sim in encoder_sims.items()}
    patch_neighbor_sets = _neighbor_sets(patch_sim, topk=topk)
    candidate_pairs: set[Tuple[int, int]] = set(_pair_candidates_from_neighbors(encoder_neighbor_sets[next(iter(encoder_neighbor_sets))]))
    for name in sorted(encoder_neighbor_sets.keys()):
        candidate_pairs.update(_pair_candidates_from_neighbors(encoder_neighbor_sets[name]))
    candidate_pairs.update(_pair_candidates_from_neighbors(patch_neighbor_sets))

    label_to_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, lab in enumerate(np.asarray(labels, dtype=int).tolist()):
        if int(lab) >= 0:
            label_to_indices[int(lab)].append(int(idx))
    positive_pairs: List[Tuple[int, int]] = []
    for idxs in label_to_indices.values():
        if len(idxs) <= 1:
            continue
        local_pairs = [(min(a, b), max(a, b)) for ai, a in enumerate(idxs) for b in idxs[ai + 1:]]
        if len(local_pairs) > int(max_same_pairs_per_id):
            choose = rng.choice(len(local_pairs), size=int(max_same_pairs_per_id), replace=False)
            local_pairs = [local_pairs[int(k)] for k in choose.tolist()]
        positive_pairs.extend(local_pairs)
    candidate_pairs.update(positive_pairs)

    pair_list = sorted(candidate_pairs)
    y_all = np.asarray([(int(labels[i]) == int(labels[j])) for i, j in pair_list], dtype=np.int32)
    pos_idx = np.where(y_all == 1)[0]
    neg_idx = np.where(y_all == 0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0:
        raise RuntimeError("Pair dataset contains only one class")
    per_view_top1: Dict[str, np.ndarray] = {}
    per_view_margin: Dict[str, np.ndarray] = {}
    for name, sim in encoder_sims.items():
        sim_ = np.asarray(sim, dtype=np.float32).copy()
        np.fill_diagonal(sim_, -1.0)
        order = np.argsort(sim_, axis=1)
        top1 = sim_[np.arange(sim_.shape[0]), order[:, -1]]
        top2 = sim_[np.arange(sim_.shape[0]), order[:, -2]]
        per_view_top1[name] = top1.astype(np.float32)
        per_view_margin[name] = (top1 - top2).astype(np.float32)

    per_class_cap = max(1, int(max_total_pairs) // 2)
    if pos_idx.size > per_class_cap:
        pos_idx = rng.choice(pos_idx, size=per_class_cap, replace=False)
    if neg_idx.size > per_class_cap:
        neg_idx = rng.choice(neg_idx, size=per_class_cap, replace=False)
    keep_idx = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(keep_idx)
    selected_pairs = [pair_list[int(k)] for k in keep_idx.tolist()]
    X = np.stack(
        [
            _make_pair_feature_vector(
                i,
                j,
                records=records,
                encoder_sims=encoder_sims,
                encoder_neighbor_sets=encoder_neighbor_sets,
                patch_sim=patch_sim,
                patch_neighbor_sets=patch_neighbor_sets,
                per_view_top1=per_view_top1,
                per_view_margin=per_view_margin,
            )
            for i, j in selected_pairs
        ],
        axis=0,
    )
    y = np.asarray([y_all[int(k)] for k in keep_idx.tolist()], dtype=np.int32)
    debug = {
        "candidate_pairs": int(len(pair_list)),
        "selected_pairs": int(len(selected_pairs)),
        "selected_positive_rate": float(np.mean(y)),
        "positive_candidates": int(len(np.where(y_all == 1)[0])),
        "negative_candidates": int(len(np.where(y_all == 0)[0])),
    }
    return X, y, debug, encoder_neighbor_sets, patch_neighbor_sets, per_view_top1, per_view_margin


def _predict_candidate_pairs(
    *,
    records: Sequence[Mapping[str, Any]],
    encoder_sims: Mapping[str, np.ndarray],
    patch_sim: np.ndarray,
    model: Any,
    topk: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    encoder_neighbor_sets = {name: _neighbor_sets(sim, topk=topk) for name, sim in encoder_sims.items()}
    patch_neighbor_sets = _neighbor_sets(patch_sim, topk=topk)
    candidate_pairs: set[Tuple[int, int]] = set()
    for name in sorted(encoder_neighbor_sets.keys()):
        candidate_pairs.update(_pair_candidates_from_neighbors(encoder_neighbor_sets[name]))
    candidate_pairs.update(_pair_candidates_from_neighbors(patch_neighbor_sets))
    pair_list = sorted(candidate_pairs)
    per_view_top1: Dict[str, np.ndarray] = {}
    per_view_margin: Dict[str, np.ndarray] = {}
    for name, sim in encoder_sims.items():
        sim_ = np.asarray(sim, dtype=np.float32).copy()
        np.fill_diagonal(sim_, -1.0)
        order = np.argsort(sim_, axis=1)
        top1 = sim_[np.arange(sim_.shape[0]), order[:, -1]]
        top2 = sim_[np.arange(sim_.shape[0]), order[:, -2]]
        per_view_top1[name] = top1.astype(np.float32)
        per_view_margin[name] = (top1 - top2).astype(np.float32)
    X = np.stack(
        [
            _make_pair_feature_vector(
                i,
                j,
                records=records,
                encoder_sims=encoder_sims,
                encoder_neighbor_sets=encoder_neighbor_sets,
                patch_sim=patch_sim,
                patch_neighbor_sets=patch_neighbor_sets,
                per_view_top1=per_view_top1,
                per_view_margin=per_view_margin,
            )
            for i, j in pair_list
        ],
        axis=0,
    )
    if hasattr(model, "predict_proba"):
        prob = np.asarray(model.predict_proba(X), dtype=np.float32)[:, 1]
    else:
        raw = np.asarray(model.decision_function(X), dtype=np.float32)
        prob = (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)
    n = int(len(records))
    sim = np.eye(n, dtype=np.float32)
    for (i, j), score in zip(pair_list, prob.tolist()):
        score_f = float(score)
        sim[i, j] = score_f
        sim[j, i] = score_f
    debug = {
        "candidate_pairs": int(len(pair_list)),
        "score_p50": float(np.percentile(prob, 50)) if prob.size > 0 else float("nan"),
        "score_p90": float(np.percentile(prob, 90)) if prob.size > 0 else float("nan"),
    }
    return sim, debug


def _summarize_clusters(labels: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(labels, dtype=int)
    if arr.size == 0:
        return {"cluster_count": 0, "singleton_ratio": float("nan"), "largest_ratio": float("nan")}
    _, counts = np.unique(arr, return_counts=True)
    counts = np.asarray(counts, dtype=np.int32)
    return {
        "cluster_count": int(counts.size),
        "singleton_ratio": float(np.mean(counts == 1)),
        "largest_ratio": float(np.max(counts) / max(1, arr.size)),
        "cluster_size_p10": float(np.percentile(counts, 10)),
        "cluster_size_p50": float(np.percentile(counts, 50)),
        "cluster_size_p90": float(np.percentile(counts, 90)),
    }


def _connected_components_from_adjacency(adj: np.ndarray) -> List[List[int]]:
    n = int(adj.shape[0])
    seen = np.zeros((n,), dtype=bool)
    comps: List[List[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [int(start)]
        seen[start] = True
        comp: List[int] = []
        while stack:
            node = int(stack.pop())
            comp.append(node)
            neigh = np.flatnonzero(adj[node])
            for nxt in neigh.tolist():
                jj = int(nxt)
                if not seen[jj]:
                    seen[jj] = True
                    stack.append(jj)
        comps.append(sorted(comp))
    return comps


def _cluster_from_pair_seed_attach(
    sim_ss: np.ndarray,
    *,
    core_threshold: float,
    attach_threshold: float,
    residual_threshold: float,
    merge_threshold: float,
    mutual_topk: int,
    min_seed_size: int,
    min_attach_edges: int,
    attach_topk: int,
    attach_margin: float,
    merge_support: int,
) -> np.ndarray:
    sim = np.asarray(sim_ss, dtype=np.float32)
    n = int(sim.shape[0])
    if n <= 1:
        return np.arange(n, dtype=int)

    neighbors = _topk_neighbors(sim, topk=max(1, int(mutual_topk)))
    neighbor_sets = [set(arr.tolist()) for arr in neighbors]
    seed_adj = np.zeros((n, n), dtype=bool)
    residual_adj = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in neighbors[i].tolist():
            jj = int(j)
            if jj <= i:
                continue
            mutual = i in neighbor_sets[jj]
            score = float(sim[i, jj])
            if mutual and score >= float(core_threshold):
                seed_adj[i, jj] = True
                seed_adj[jj, i] = True
            elif mutual and score >= float(residual_threshold):
                residual_adj[i, jj] = True
                residual_adj[jj, i] = True

    labels = np.full((n,), -1, dtype=int)
    clusters: List[List[int]] = []
    for comp in _connected_components_from_adjacency(seed_adj):
        if len(comp) < max(2, int(min_seed_size)):
            continue
        cid = len(clusters)
        clusters.append(list(comp))
        for idx in comp:
            labels[int(idx)] = cid

    attach_topk = max(1, int(attach_topk))
    min_attach_edges = max(1, int(min_attach_edges))
    changed = True
    while changed:
        changed = False
        pending = [int(i) for i in np.where(labels < 0)[0].tolist()]
        if not pending or not clusters:
            break
        # Process higher-confidence nodes first.
        pending.sort(key=lambda idx: float(np.max(sim[idx, :])), reverse=True)
        for idx in pending:
            best_cid = -1
            best_score = -1.0
            second_score = -1.0
            for cid, members in enumerate(clusters):
                if not members:
                    continue
                vals = np.asarray(sim[idx, members], dtype=np.float32)
                support_mask = vals >= float(attach_threshold)
                support_count = int(np.count_nonzero(support_mask))
                if support_count < min_attach_edges:
                    continue
                support_vals = np.sort(vals[support_mask])
                top_vals = support_vals[-min(attach_topk, support_vals.size):]
                score = float(np.mean(top_vals))
                if score > best_score:
                    second_score = best_score
                    best_score = score
                    best_cid = int(cid)
                elif score > second_score:
                    second_score = score
            if best_cid < 0:
                continue
            if best_score < float(attach_threshold):
                continue
            if second_score >= 0.0 and (best_score - second_score) < float(attach_margin):
                continue
            labels[idx] = int(best_cid)
            clusters[best_cid].append(int(idx))
            changed = True

    residual_nodes = [int(i) for i in np.where(labels < 0)[0].tolist()]
    if residual_nodes:
        index_map = {int(node): pos for pos, node in enumerate(residual_nodes)}
        sub_adj = np.zeros((len(residual_nodes), len(residual_nodes)), dtype=bool)
        for ii, node_i in enumerate(residual_nodes):
            for node_j in residual_adj[node_i].nonzero()[0].tolist():
                jj = index_map.get(int(node_j))
                if jj is None or jj <= ii:
                    continue
                sub_adj[ii, jj] = True
                sub_adj[jj, ii] = True
        for comp_local in _connected_components_from_adjacency(sub_adj):
            comp = [residual_nodes[int(k)] for k in comp_local]
            if len(comp) >= 2:
                cid = len(clusters)
                clusters.append(list(comp))
                for idx in comp:
                    labels[int(idx)] = cid

    # Conservative cluster merge: only merge when several cross edges are very strong.
    merged = True
    while merged and len(clusters) >= 2:
        merged = False
        best_pair: Optional[Tuple[int, int]] = None
        best_pair_score = -1.0
        for a in range(len(clusters)):
            members_a = [int(x) for x in clusters[a] if labels[int(x)] == a]
            if not members_a:
                continue
            for b in range(a + 1, len(clusters)):
                members_b = [int(x) for x in clusters[b] if labels[int(x)] == b]
                if not members_b:
                    continue
                block = np.asarray(sim[np.ix_(members_a, members_b)], dtype=np.float32)
                support_mask = block >= float(merge_threshold)
                support_count = int(np.count_nonzero(support_mask))
                if support_count < max(2, int(merge_support)):
                    continue
                top_vals = np.sort(block[support_mask])
                score = float(np.mean(top_vals[-min(attach_topk, top_vals.size):]))
                if score > best_pair_score:
                    best_pair_score = score
                    best_pair = (int(a), int(b))
        if best_pair is None:
            break
        a, b = best_pair
        if best_pair_score < float(merge_threshold):
            break
        for idx in clusters[b]:
            if labels[int(idx)] == b:
                labels[int(idx)] = a
                clusters[a].append(int(idx))
        clusters[b] = []
        merged = True

    next_label = len([1 for members in clusters if members])
    remap: Dict[int, int] = {}
    for idx in range(n):
        if labels[idx] < 0:
            labels[idx] = next_label
            next_label += 1
        raw = int(labels[idx])
        if raw not in remap:
            remap[raw] = len(remap)
        labels[idx] = remap[raw]
    return labels.astype(int)


def _cluster_with_backend(
    sim_ss: np.ndarray,
    *,
    backend: str,
    threshold: float,
    core_threshold: Optional[float] = None,
    attach_threshold: Optional[float] = None,
    residual_threshold: Optional[float] = None,
    merge_threshold: Optional[float] = None,
    mutual_topk: int = 8,
    min_seed_size: int = 2,
    min_attach_edges: int = 2,
    attach_topk: int = 3,
    attach_margin: float = 0.03,
    merge_support: int = 2,
    recursive_split_min_size: int = 6,
    recursive_force_cluster_size: int = 24,
    recursive_max_component_ratio: float = 0.92,
    giant_cluster_size: int = 48,
    giant_split_min_size: int = 8,
    giant_max_component_ratio: float = 0.90,
) -> np.ndarray:
    backend = str(backend).strip().lower()
    if backend == "louvain_split_cc":
        base = _cluster_from_similarity(sim_ss, threshold=float(threshold), backend="louvain")
        sim = np.asarray(sim_ss, dtype=np.float32)
        split_threshold = float(core_threshold if core_threshold is not None else min(0.99, float(threshold) + 0.12))
        split_min_size = max(2, int(min_seed_size))
        labels = np.asarray(base, dtype=int).copy()
        next_label = int(np.max(labels)) + 1 if labels.size else 0
        for cid in sorted(set(labels.tolist())):
            member_idx = np.where(labels == int(cid))[0]
            if member_idx.size < split_min_size:
                continue
            sub = np.asarray(sim[np.ix_(member_idx, member_idx)], dtype=np.float32)
            adj = sub >= float(split_threshold)
            np.fill_diagonal(adj, False)
            comps = _connected_components_from_adjacency(adj)
            if len(comps) <= 1:
                continue
            if max(len(comp) for comp in comps) / max(1, member_idx.size) > 0.98:
                continue
            first = True
            for comp in comps:
                comp_members = member_idx[np.asarray(comp, dtype=np.int64)]
                if first:
                    labels[comp_members] = int(cid)
                    first = False
                else:
                    labels[comp_members] = int(next_label)
                    next_label += 1
        remap: Dict[int, int] = {}
        out = np.empty_like(labels, dtype=int)
        for idx, raw in enumerate(labels.tolist()):
            raw_i = int(raw)
            if raw_i not in remap:
                remap[raw_i] = len(remap)
            out[idx] = remap[raw_i]
        return out
    if backend == "louvain_split_cc_recursive":
        base = _cluster_from_similarity(sim_ss, threshold=float(threshold), backend="louvain")
        sim = np.asarray(sim_ss, dtype=np.float32)
        base_split_thr = float(core_threshold if core_threshold is not None else min(0.99, float(threshold) + 0.12))
        split_thresholds = sorted(
            {
                float(np.clip(base_split_thr + delta, 0.0, 0.995))
                for delta in (0.0, 0.03, 0.06, 0.09)
            }
        )
        split_min_size = max(2, int(recursive_split_min_size))
        force_cluster_size = max(split_min_size + 2, int(recursive_force_cluster_size))
        max_component_ratio = float(recursive_max_component_ratio)
        labels = np.asarray(base, dtype=int).copy()

        def _try_split(member_idx: np.ndarray) -> Optional[List[np.ndarray]]:
            sub = np.asarray(sim[np.ix_(member_idx, member_idx)], dtype=np.float32)
            for split_thr in split_thresholds:
                adj = sub >= float(split_thr)
                np.fill_diagonal(adj, False)
                comps = _connected_components_from_adjacency(adj)
                comps = [member_idx[np.asarray(comp, dtype=np.int64)] for comp in comps if len(comp) > 0]
                if len(comps) <= 1:
                    continue
                largest_ratio = max(len(comp) for comp in comps) / max(1, member_idx.size)
                if largest_ratio > max_component_ratio and member_idx.size < force_cluster_size:
                    continue
                return comps
            if member_idx.size < force_cluster_size:
                return None
            sub_labels = _cluster_from_similarity(
                sub,
                threshold=float(min(0.99, float(threshold) + 0.08)),
                backend="louvain",
            )
            uniq, counts = np.unique(sub_labels, return_counts=True)
            if uniq.size <= 1:
                return None
            if float(np.max(counts) / max(1, member_idx.size)) > max_component_ratio:
                return None
            return [member_idx[np.where(sub_labels == int(cid))[0]] for cid in uniq.tolist()]

        next_label = int(np.max(labels)) + 1 if labels.size else 0
        pending = [np.where(labels == int(cid))[0] for cid in sorted(set(labels.tolist()))]
        while pending:
            member_idx = pending.pop()
            if member_idx.size < split_min_size:
                continue
            comps = _try_split(member_idx)
            if comps is None:
                continue
            base_cid = int(labels[int(member_idx[0])])
            first = True
            for comp_members in comps:
                if comp_members.size <= 0:
                    continue
                if first:
                    labels[comp_members] = int(base_cid)
                    first = False
                else:
                    labels[comp_members] = int(next_label)
                    next_label += 1
                if comp_members.size >= split_min_size:
                    pending.append(np.asarray(comp_members, dtype=np.int64))
        remap: Dict[int, int] = {}
        out = np.empty_like(labels, dtype=int)
        for idx, raw in enumerate(labels.tolist()):
            raw_i = int(raw)
            if raw_i not in remap:
                remap[raw_i] = len(remap)
            out[idx] = remap[raw_i]
        return out
    if backend == "louvain_split_cc_giantrefine":
        base = _cluster_with_backend(
            sim_ss,
            backend="louvain_split_cc",
            threshold=float(threshold),
            core_threshold=core_threshold,
            attach_threshold=attach_threshold,
            residual_threshold=residual_threshold,
            merge_threshold=merge_threshold,
            mutual_topk=mutual_topk,
            min_seed_size=min_seed_size,
            min_attach_edges=min_attach_edges,
            attach_topk=attach_topk,
            attach_margin=attach_margin,
            merge_support=merge_support,
            recursive_split_min_size=recursive_split_min_size,
            recursive_force_cluster_size=recursive_force_cluster_size,
            recursive_max_component_ratio=recursive_max_component_ratio,
        )
        sim = np.asarray(sim_ss, dtype=np.float32)
        base_split_thr = float(core_threshold if core_threshold is not None else min(0.99, float(threshold) + 0.12))
        split_thresholds = sorted(
            {
                float(np.clip(base_split_thr + delta, 0.0, 0.995))
                for delta in (0.0, 0.03, 0.06, 0.09)
            }
        )
        split_min_size = max(2, int(giant_split_min_size))
        force_cluster_size = max(split_min_size + 2, int(giant_cluster_size))
        max_component_ratio = float(giant_max_component_ratio)
        labels = np.asarray(base, dtype=int).copy()
        next_label = int(np.max(labels)) + 1 if labels.size else 0
        pending = [np.where(labels == int(cid))[0] for cid in sorted(set(labels.tolist()))]
        while pending:
            member_idx = pending.pop()
            if member_idx.size < force_cluster_size:
                continue
            sub = np.asarray(sim[np.ix_(member_idx, member_idx)], dtype=np.float32)
            comps_out: Optional[List[np.ndarray]] = None
            for split_thr in split_thresholds:
                adj = sub >= float(split_thr)
                np.fill_diagonal(adj, False)
                comps = _connected_components_from_adjacency(adj)
                comps = [member_idx[np.asarray(comp, dtype=np.int64)] for comp in comps if len(comp) > 0]
                if len(comps) <= 1:
                    continue
                largest_ratio = max(len(comp) for comp in comps) / max(1, member_idx.size)
                if largest_ratio > max_component_ratio:
                    continue
                comps_out = comps
                break
            if comps_out is None:
                sub_labels = _cluster_from_similarity(
                    sub,
                    threshold=float(min(0.99, float(threshold) + 0.08)),
                    backend="louvain",
                )
                uniq, counts = np.unique(sub_labels, return_counts=True)
                if uniq.size > 1 and float(np.max(counts) / max(1, member_idx.size)) <= max_component_ratio:
                    comps_out = [member_idx[np.where(sub_labels == int(cid))[0]] for cid in uniq.tolist()]
            if comps_out is None:
                continue
            base_cid = int(labels[int(member_idx[0])])
            first = True
            for comp_members in comps_out:
                if comp_members.size <= 0:
                    continue
                if first:
                    labels[comp_members] = int(base_cid)
                    first = False
                else:
                    labels[comp_members] = int(next_label)
                    next_label += 1
                if comp_members.size >= force_cluster_size:
                    pending.append(np.asarray(comp_members, dtype=np.int64))
        remap: Dict[int, int] = {}
        out = np.empty_like(labels, dtype=int)
        for idx, raw in enumerate(labels.tolist()):
            raw_i = int(raw)
            if raw_i not in remap:
                remap[raw_i] = len(remap)
            out[idx] = remap[raw_i]
        return out
    if backend != "pair_seed_attach":
        return _cluster_from_similarity(sim_ss, threshold=float(threshold), backend=str(backend))
    base_thr = float(threshold)
    return _cluster_from_pair_seed_attach(
        sim_ss,
        core_threshold=float(core_threshold if core_threshold is not None else min(0.98, base_thr + 0.10)),
        attach_threshold=float(attach_threshold if attach_threshold is not None else base_thr),
        residual_threshold=float(residual_threshold if residual_threshold is not None else min(0.98, base_thr + 0.04)),
        merge_threshold=float(merge_threshold if merge_threshold is not None else min(0.99, base_thr + 0.08)),
        mutual_topk=int(mutual_topk),
        min_seed_size=int(min_seed_size),
        min_attach_edges=int(min_attach_edges),
        attach_topk=int(attach_topk),
        attach_margin=float(attach_margin),
        merge_support=int(merge_support),
    )


def _extract_features_for_dataset(
    *,
    base_run_dirs: Sequence[str],
    dataset: Any,
    dataset_name: str,
    identity_encoder: IdentityLabelEncoder,
    device: str,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, List[Mapping[str, Any]], np.ndarray]:
    records_ref: Optional[List[Mapping[str, Any]]] = None
    labels_ref: Optional[np.ndarray] = None
    encoder_feats: Dict[str, np.ndarray] = {}
    for run_dir in base_run_dirs:
        run_name = Path(run_dir).name
        encoder, run_args, input_size, mean, std, image_preprocess = _load_encoder_from_run(
            run_dir,
            dataset_name=str(dataset_name),
            device=str(device),
        )
        transform = _build_runtime_transform(run_args, input_size, is_training=False, mean=mean, std=std)
        feats, labels, records, _ = _extract_dataset_embeddings_with_debug(
            encoder=encoder,
            wl_dataset=dataset,
            transform=transform,
            identity_encoder=identity_encoder,
            image_preprocess=image_preprocess,
            device=str(device),
            eval_batch_size=int(getattr(run_args, "eval_batch_size", 64)),
            num_workers=int(getattr(run_args, "num_workers", 8)),
            seed=int(getattr(run_args, "seed", 42)),
            eval_hflip_tta=False,
        )
        encoder_feats[run_name] = _normalize_rows(feats)
        if records_ref is None:
            records_ref = list(records)
            labels_ref = np.asarray(labels, dtype=int)
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    assert records_ref is not None and labels_ref is not None
    patch_desc = _compute_patch_descriptors(
        records_ref,
        root="./animal-clef-2026",
        image_size=256,
    )
    return encoder_feats, patch_desc, records_ref, labels_ref


def _write_submission(
    *,
    records: Sequence[Mapping[str, Any]],
    labels: np.ndarray,
    out_csv: str,
    dataset_name: str,
) -> None:
    image_ids = [str(rec.get("image_id")) for rec in records]
    cluster_names = [f"cluster_{dataset_name}_{int(x)}" for x in np.asarray(labels, dtype=int).tolist()]
    pd.DataFrame({"image_id": image_ids, "cluster": cluster_names}).to_csv(out_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a supervised Lynx pair-classifier discovery pipeline.")
    parser.add_argument("--root", default="./animal-clef-2026")
    parser.add_argument("--dataset-name", default="LynxID2025")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--base-run-dirs", default=",".join(DEFAULT_BASE_RUNS))
    parser.add_argument("--topk-train", type=int, default=24)
    parser.add_argument("--topk-val", type=int, default=32)
    parser.add_argument("--max-same-pairs-per-id", type=int, default=300)
    parser.add_argument("--max-train-pairs", type=int, default=120000)
    parser.add_argument("--patch-image-size", type=int, default=256)
    parser.add_argument("--thresholds", default="0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80")
    parser.add_argument("--cluster-backends", default="louvain,louvain_split_cc,louvain_split_cc_giantrefine,louvain_split_cc_recursive,hclust,connected_components,pair_seed_attach")
    parser.add_argument("--core-thresholds", default="0.84,0.88,0.90")
    parser.add_argument("--attach-thresholds", default="0.72,0.75,0.78,0.80")
    parser.add_argument("--residual-thresholds", default="0.78,0.82")
    parser.add_argument("--merge-thresholds", default="0.84,0.88")
    parser.add_argument("--mutual-topks", default="6,8")
    parser.add_argument("--min-seed-sizes", default="2")
    parser.add_argument("--min-attach-edges", default="2")
    parser.add_argument("--attach-topks", default="3")
    parser.add_argument("--attach-margins", default="0.02,0.04")
    parser.add_argument("--merge-supports", default="2,3")
    parser.add_argument("--recursive-split-min-size", type=int, default=6)
    parser.add_argument("--recursive-force-cluster-size", type=int, default=24)
    parser.add_argument("--recursive-max-component-ratio", type=float, default=0.92)
    parser.add_argument("--giant-cluster-size", type=int, default=48)
    parser.add_argument("--giant-split-min-size", type=int, default=8)
    parser.add_argument("--giant-max-component-ratio", type=float, default=0.90)
    parser.add_argument("--fulltrain-save-csv", action="store_true")
    parser.add_argument("--save-debug-arrays", action="store_true")
    parser.add_argument("--out-dir", default="runs/lynx_pair_classifier_pipeline_20260424")
    args = parser.parse_args()

    seed_everything(42)
    rng = np.random.default_rng(42)
    os.makedirs(args.out_dir, exist_ok=True)

    base_run_dirs = [str(x).strip() for x in str(args.base_run_dirs).split(",") if str(x).strip()]
    if not base_run_dirs:
        raise RuntimeError("No base runs provided")
    run_args0 = _load_args_from_run(base_run_dirs[0])
    dataset_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    identity_encoder = IdentityLabelEncoder(dataset_full.metadata["identity"])
    train_split = dataset_full.get_subset(dataset_full.df["split"] == "train")
    full_ds = train_split.get_subset(train_split.df["dataset"] == str(args.dataset_name))
    train_ds, val_ds, split_info = split_train_cluster_val(
        full_ds,
        getattr(run_args0, "val_frac"),
        seed=int(getattr(run_args0, "seed", 42)),
        cap_per_identity=int(getattr(run_args0, "val_cluster_cap_per_identity", 32)),
        min_per_identity=int(getattr(run_args0, "val_cluster_min_per_identity", 12)),
    )
    if val_ds is None or len(val_ds) <= 1:
        raise RuntimeError("Validation split is empty")

    train_records_ref: Optional[List[Mapping[str, Any]]] = None
    val_records_ref: Optional[List[Mapping[str, Any]]] = None
    train_labels_ref: Optional[np.ndarray] = None
    val_labels_ref: Optional[np.ndarray] = None
    encoder_feats_train: Dict[str, np.ndarray] = {}
    encoder_feats_val: Dict[str, np.ndarray] = {}

    for run_dir in base_run_dirs:
        run_name = Path(run_dir).name
        encoder, run_args, input_size, mean, std, image_preprocess = _load_encoder_from_run(
            run_dir,
            dataset_name=str(args.dataset_name),
            device=str(args.device),
        )
        transform = _build_runtime_transform(run_args, input_size, is_training=False, mean=mean, std=std)
        train_feats, train_labels, train_records, _ = _extract_dataset_embeddings_with_debug(
            encoder=encoder,
            wl_dataset=train_ds,
            transform=transform,
            identity_encoder=identity_encoder,
            image_preprocess=image_preprocess,
            device=str(args.device),
            eval_batch_size=int(getattr(run_args, "eval_batch_size", 64)),
            num_workers=int(getattr(run_args, "num_workers", 8)),
            seed=int(getattr(run_args, "seed", 42)),
            eval_hflip_tta=False,
        )
        val_feats, val_labels, val_records, _ = _extract_dataset_embeddings_with_debug(
            encoder=encoder,
            wl_dataset=val_ds,
            transform=transform,
            identity_encoder=identity_encoder,
            image_preprocess=image_preprocess,
            device=str(args.device),
            eval_batch_size=int(getattr(run_args, "eval_batch_size", 64)),
            num_workers=int(getattr(run_args, "num_workers", 8)),
            seed=int(getattr(run_args, "seed", 42)),
            eval_hflip_tta=False,
        )
        encoder_feats_train[run_name] = _normalize_rows(train_feats)
        encoder_feats_val[run_name] = _normalize_rows(val_feats)
        if train_records_ref is None:
            train_records_ref = list(train_records)
            val_records_ref = list(val_records)
            train_labels_ref = np.asarray(train_labels, dtype=int)
            val_labels_ref = np.asarray(val_labels, dtype=int)
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert train_records_ref is not None and val_records_ref is not None
    assert train_labels_ref is not None and val_labels_ref is not None

    patch_desc_train = _compute_patch_descriptors(
        train_records_ref,
        root=args.root,
        image_size=int(args.patch_image_size),
    )
    patch_desc_val = _compute_patch_descriptors(
        val_records_ref,
        root=args.root,
        image_size=int(args.patch_image_size),
    )

    encoder_sims_train = {name: np.asarray(feats @ feats.T, dtype=np.float32) for name, feats in encoder_feats_train.items()}
    encoder_sims_val = {name: np.asarray(feats @ feats.T, dtype=np.float32) for name, feats in encoder_feats_val.items()}
    patch_sim_train = np.asarray(patch_desc_train @ patch_desc_train.T, dtype=np.float32)
    patch_sim_val = np.asarray(patch_desc_val @ patch_desc_val.T, dtype=np.float32)

    X_train, y_train, train_debug, _, _, _, _ = _build_pair_dataset(
        records=train_records_ref,
        labels=train_labels_ref,
        encoder_sims=encoder_sims_train,
        patch_sim=patch_sim_train,
        topk=int(args.topk_train),
        max_same_pairs_per_id=int(args.max_same_pairs_per_id),
        max_total_pairs=int(args.max_train_pairs),
        rng=rng,
    )

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=6,
            max_iter=250,
            min_samples_leaf=20,
            l2_regularization=1e-3,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=42,
        )
    except Exception:
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=400,
            random_state=42,
        )
    model.fit(X_train, y_train)

    val_pair_sim, val_pair_debug = _predict_candidate_pairs(
        records=val_records_ref,
        encoder_sims=encoder_sims_val,
        patch_sim=patch_sim_val,
        model=model,
        topk=int(args.topk_val),
    )

    if bool(args.save_debug_arrays):
        np.save(os.path.join(args.out_dir, "val_pair_sim.npy"), val_pair_sim)
        np.save(os.path.join(args.out_dir, "val_labels.npy"), val_labels_ref)

    thresholds = [float(x) for x in str(args.thresholds).split(",") if str(x).strip()]
    backends = [str(x).strip() for x in str(args.cluster_backends).split(",") if str(x).strip()]
    core_thresholds = [float(x) for x in str(args.core_thresholds).split(",") if str(x).strip()]
    attach_thresholds = [float(x) for x in str(args.attach_thresholds).split(",") if str(x).strip()]
    residual_thresholds = [float(x) for x in str(args.residual_thresholds).split(",") if str(x).strip()]
    merge_thresholds = [float(x) for x in str(args.merge_thresholds).split(",") if str(x).strip()]
    mutual_topks = [int(x) for x in str(args.mutual_topks).split(",") if str(x).strip()]
    min_seed_sizes = [int(x) for x in str(args.min_seed_sizes).split(",") if str(x).strip()]
    min_attach_edges_grid = [int(x) for x in str(args.min_attach_edges).split(",") if str(x).strip()]
    attach_topks = [int(x) for x in str(args.attach_topks).split(",") if str(x).strip()]
    attach_margins = [float(x) for x in str(args.attach_margins).split(",") if str(x).strip()]
    merge_supports = [int(x) for x in str(args.merge_supports).split(",") if str(x).strip()]
    results: List[Dict[str, Any]] = []
    best: Optional[Dict[str, Any]] = None
    for backend in backends:
        if backend != "pair_seed_attach":
            for thr in thresholds:
                pred = _cluster_with_backend(
                    val_pair_sim,
                    threshold=float(thr),
                    backend=str(backend),
                    recursive_split_min_size=int(args.recursive_split_min_size),
                    recursive_force_cluster_size=int(args.recursive_force_cluster_size),
                    recursive_max_component_ratio=float(args.recursive_max_component_ratio),
                    giant_cluster_size=int(args.giant_cluster_size),
                    giant_split_min_size=int(args.giant_split_min_size),
                    giant_max_component_ratio=float(args.giant_max_component_ratio),
                )
                ari = float(adjusted_rand_score(val_labels_ref, pred))
                summary = _summarize_clusters(pred)
                row = {
                    "backend": str(backend),
                    "threshold": float(thr),
                    "ari_all": float(ari),
                    **summary,
                }
                results.append(row)
                if best is None or float(row["ari_all"]) > float(best["ari_all"]):
                    best = dict(row)
            continue
        for core_thr in core_thresholds:
            for attach_thr in attach_thresholds:
                for residual_thr in residual_thresholds:
                    for merge_thr in merge_thresholds:
                        for mutual_topk in mutual_topks:
                            for min_seed_size in min_seed_sizes:
                                for min_attach_edges in min_attach_edges_grid:
                                    for attach_topk in attach_topks:
                                        for attach_margin in attach_margins:
                                            for merge_support in merge_supports:
                                                pred = _cluster_with_backend(
                                                    val_pair_sim,
                                                    threshold=float(attach_thr),
                                                    backend="pair_seed_attach",
                                                    core_threshold=float(core_thr),
                                                    attach_threshold=float(attach_thr),
                                                    residual_threshold=float(residual_thr),
                                                    merge_threshold=float(merge_thr),
                                                    mutual_topk=int(mutual_topk),
                                                    min_seed_size=int(min_seed_size),
                                                    min_attach_edges=int(min_attach_edges),
                                                    attach_topk=int(attach_topk),
                                                    attach_margin=float(attach_margin),
                                                    merge_support=int(merge_support),
                                                    recursive_split_min_size=int(args.recursive_split_min_size),
                                                    recursive_force_cluster_size=int(args.recursive_force_cluster_size),
                                                    recursive_max_component_ratio=float(args.recursive_max_component_ratio),
                                                    giant_cluster_size=int(args.giant_cluster_size),
                                                    giant_split_min_size=int(args.giant_split_min_size),
                                                    giant_max_component_ratio=float(args.giant_max_component_ratio),
                                                )
                                                ari = float(adjusted_rand_score(val_labels_ref, pred))
                                                summary = _summarize_clusters(pred)
                                                row = {
                                                    "backend": "pair_seed_attach",
                                                    "threshold": float(attach_thr),
                                                    "core_threshold": float(core_thr),
                                                    "attach_threshold": float(attach_thr),
                                                    "residual_threshold": float(residual_thr),
                                                    "merge_threshold": float(merge_thr),
                                                    "mutual_topk": int(mutual_topk),
                                                    "min_seed_size": int(min_seed_size),
                                                    "min_attach_edges": int(min_attach_edges),
                                                    "attach_topk": int(attach_topk),
                                                    "attach_margin": float(attach_margin),
                                                    "merge_support": int(merge_support),
                                                    "ari_all": float(ari),
                                                    **summary,
                                                }
                                                results.append(row)
                                                if best is None or float(row["ari_all"]) > float(best["ari_all"]):
                                                    best = dict(row)

    summary = {
        "base_run_dirs": list(base_run_dirs),
        "split_info": split_info,
        "train_pair_debug": train_debug,
        "val_pair_debug": val_pair_debug,
        "best": best,
        "results": results,
    }
    with open(os.path.join(args.out_dir, "lynx_pair_classifier_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    pd.DataFrame(results).sort_values(["ari_all", "backend", "threshold"], ascending=[False, True, True]).to_csv(
        os.path.join(args.out_dir, "lynx_pair_classifier_grid.csv"),
        index=False,
    )

    if best is not None and bool(args.fulltrain_save_csv):
        train_split_all = dataset_full.get_subset(dataset_full.df["split"] == "train")
        full_train_ds = train_split_all.get_subset(train_split_all.df["dataset"] == str(args.dataset_name))
        test_split = dataset_full.get_subset(dataset_full.df["split"] == "test")
        test_ds = test_split.get_subset(test_split.df["dataset"] == str(args.dataset_name))
        if len(full_train_ds) == 0 or len(test_ds) == 0:
            raise RuntimeError("Full-train or test split is empty")

        full_train_records_ref: Optional[List[Mapping[str, Any]]] = None
        test_records_ref: Optional[List[Mapping[str, Any]]] = None
        full_train_labels_ref: Optional[np.ndarray] = None
        encoder_feats_full_train: Dict[str, np.ndarray] = {}
        encoder_feats_test: Dict[str, np.ndarray] = {}
        for run_dir in base_run_dirs:
            run_name = Path(run_dir).name
            encoder, run_args, input_size, mean, std, image_preprocess = _load_encoder_from_run(
                run_dir,
                dataset_name=str(args.dataset_name),
                device=str(args.device),
            )
            transform = _build_runtime_transform(run_args, input_size, is_training=False, mean=mean, std=std)
            full_train_feats, full_train_labels, full_train_records, _ = _extract_dataset_embeddings_with_debug(
                encoder=encoder,
                wl_dataset=full_train_ds,
                transform=transform,
                identity_encoder=identity_encoder,
                image_preprocess=image_preprocess,
                device=str(args.device),
                eval_batch_size=int(getattr(run_args, "eval_batch_size", 64)),
                num_workers=int(getattr(run_args, "num_workers", 8)),
                seed=int(getattr(run_args, "seed", 42)),
                eval_hflip_tta=False,
            )
            test_feats, _, test_records, _ = _extract_dataset_embeddings_with_debug(
                encoder=encoder,
                wl_dataset=test_ds,
                transform=transform,
                identity_encoder=identity_encoder,
                image_preprocess=image_preprocess,
                device=str(args.device),
                eval_batch_size=int(getattr(run_args, "eval_batch_size", 64)),
                num_workers=int(getattr(run_args, "num_workers", 8)),
                seed=int(getattr(run_args, "seed", 42)),
                eval_hflip_tta=False,
            )
            encoder_feats_full_train[run_name] = _normalize_rows(full_train_feats)
            encoder_feats_test[run_name] = _normalize_rows(test_feats)
            if full_train_records_ref is None:
                full_train_records_ref = list(full_train_records)
                test_records_ref = list(test_records)
                full_train_labels_ref = np.asarray(full_train_labels, dtype=int)
            del encoder
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        assert full_train_records_ref is not None and test_records_ref is not None
        assert full_train_labels_ref is not None

        patch_desc_full_train = _compute_patch_descriptors(
            full_train_records_ref,
            root=args.root,
            image_size=int(args.patch_image_size),
        )
        patch_desc_test = _compute_patch_descriptors(
            test_records_ref,
            root=args.root,
            image_size=int(args.patch_image_size),
        )
        encoder_sims_full_train = {
            name: np.asarray(feats @ feats.T, dtype=np.float32)
            for name, feats in encoder_feats_full_train.items()
        }
        encoder_sims_test = {
            name: np.asarray(feats @ feats.T, dtype=np.float32)
            for name, feats in encoder_feats_test.items()
        }
        patch_sim_full_train = np.asarray(patch_desc_full_train @ patch_desc_full_train.T, dtype=np.float32)
        patch_sim_test = np.asarray(patch_desc_test @ patch_desc_test.T, dtype=np.float32)

        X_full_train, y_full_train, full_train_debug, _, _, _, _ = _build_pair_dataset(
            records=full_train_records_ref,
            labels=full_train_labels_ref,
            encoder_sims=encoder_sims_full_train,
            patch_sim=patch_sim_full_train,
            topk=int(args.topk_train),
            max_same_pairs_per_id=int(args.max_same_pairs_per_id),
            max_total_pairs=int(args.max_train_pairs),
            rng=rng,
        )
        model.fit(X_full_train, y_full_train)
        test_pair_sim, test_pair_debug = _predict_candidate_pairs(
            records=test_records_ref,
            encoder_sims=encoder_sims_test,
            patch_sim=patch_sim_test,
            model=model,
            topk=int(args.topk_val),
        )
        best_backend = str(best["backend"])
        pred_test = _cluster_with_backend(
            test_pair_sim,
            threshold=float(best.get("threshold", best.get("attach_threshold", 0.8))),
            backend=best_backend,
            core_threshold=float(best.get("core_threshold")) if best.get("core_threshold") is not None else None,
            attach_threshold=float(best.get("attach_threshold")) if best.get("attach_threshold") is not None else None,
            residual_threshold=float(best.get("residual_threshold")) if best.get("residual_threshold") is not None else None,
            merge_threshold=float(best.get("merge_threshold")) if best.get("merge_threshold") is not None else None,
            mutual_topk=int(best.get("mutual_topk", 8)),
            min_seed_size=int(best.get("min_seed_size", 2)),
            min_attach_edges=int(best.get("min_attach_edges", 2)),
            attach_topk=int(best.get("attach_topk", 3)),
            attach_margin=float(best.get("attach_margin", 0.03)),
            merge_support=int(best.get("merge_support", 2)),
            recursive_split_min_size=int(args.recursive_split_min_size),
            recursive_force_cluster_size=int(args.recursive_force_cluster_size),
            recursive_max_component_ratio=float(args.recursive_max_component_ratio),
            giant_cluster_size=int(args.giant_cluster_size),
            giant_split_min_size=int(args.giant_split_min_size),
            giant_max_component_ratio=float(args.giant_max_component_ratio),
        )
        submission_csv = os.path.join(args.out_dir, f"submission_{args.dataset_name}_pairclassifier.csv")
        _write_submission(
            records=test_records_ref,
            labels=pred_test,
            out_csv=submission_csv,
            dataset_name=str(args.dataset_name),
        )
        summary["fulltrain"] = {
            "train_pair_debug": full_train_debug,
            "test_pair_debug": test_pair_debug,
            "submission_csv": submission_csv,
            "test_cluster_summary": _summarize_clusters(pred_test),
        }
        with open(os.path.join(args.out_dir, "lynx_pair_classifier_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
