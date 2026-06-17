from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score, average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from wildlife_datasets.datasets import AnimalCLEF2026

from lynx_pair_classifier_pipeline import (
    DEFAULT_BASE_RUNS,
    _build_pair_dataset,
    _cluster_with_backend,
    _extract_features_for_dataset,
    _predict_candidate_pairs,
)
from score_lynx_test_candidate import DEFAULT_BASELINE_SUBMISSION
from train_common_v3_new import IdentityLabelEncoder, seed_everything
from train_common_v4 import split_train_cluster_val


DATASET_NAME = "LynxID2025"
BEST_LYNX_BASELINE = "./runs/candidates/lynx_louvainsplit_mid_excltop5/submission_lynx_louvainsplit_mid_excltop5.csv"
CLUSTER_PREFIX = "cluster_LynxID2025_"


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


def _orientation_onehot(records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    codebook = {"unknown": 0, "": 0, "left": 1, "right": 2, "front": 3, "back": 4}
    out = np.zeros((len(records), 5), dtype=np.float32)
    for idx, rec in enumerate(records):
        code = codebook.get(str(rec.get("orientation", "") or "").strip().lower(), 0)
        out[idx, int(code)] = 1.0
    return out


def _build_image_cache(
    encoder_feats: Mapping[str, np.ndarray],
    patch_desc: Optional[np.ndarray],
    records: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    blocks = [_normalize_rows(np.asarray(encoder_feats[name], dtype=np.float32)) for name in sorted(encoder_feats.keys())]
    if patch_desc is not None:
        blocks.append(_normalize_rows(np.asarray(patch_desc, dtype=np.float32)))
    blocks.append(_orientation_onehot(records))
    return np.concatenate(blocks, axis=1).astype(np.float32)


def _fit_teacher(
    *,
    records: Sequence[Mapping[str, Any]],
    labels: np.ndarray,
    encoder_sims: Mapping[str, np.ndarray],
    patch_sim: np.ndarray,
    topk: int,
    max_pairs: int,
    rng: np.random.Generator,
):
    X_train, y_train, debug, _, _, _, _ = _build_pair_dataset(
        records=records,
        labels=labels,
        encoder_sims=encoder_sims,
        patch_sim=patch_sim,
        topk=int(topk),
        max_same_pairs_per_id=300,
        max_total_pairs=int(max_pairs),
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

        model = LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=400, random_state=42)
    model.fit(X_train, y_train)
    sim, pair_debug = _predict_candidate_pairs(
        records=records,
        encoder_sims=encoder_sims,
        patch_sim=patch_sim,
        model=model,
        topk=int(topk),
    )
    return model, sim.astype(np.float32), {"train_debug": debug, "pair_debug": pair_debug}


def _pairs_from_teacher_matrix(
    teacher_sim: np.ndarray,
    labels: np.ndarray,
    *,
    pos_threshold: float,
    neg_threshold: float,
) -> List[Tuple[int, int, float, float]]:
    n = int(teacher_sim.shape[0])
    out: List[Tuple[int, int, float, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            score = float(teacher_sim[i, j])
            if score >= float(pos_threshold) or (score > 0.0 and score <= float(neg_threshold)):
                gt = float(int(labels[i]) == int(labels[j]))
                out.append((int(i), int(j), gt, float(score)))
    return out


def _sample_gt_pairs(labels: np.ndarray, max_pos_per_id: int, random_neg_per_sample: int, seed: int) -> List[Tuple[int, int, float, float]]:
    rng = np.random.default_rng(int(seed))
    labels = np.asarray(labels, dtype=int)
    label_to_idx: Dict[int, List[int]] = defaultdict(list)
    for idx, lab in enumerate(labels.tolist()):
        label_to_idx[int(lab)].append(int(idx))
    all_idx = np.arange(labels.shape[0], dtype=np.int32)
    pairs: List[Tuple[int, int, float, float]] = []
    for idxs in label_to_idx.values():
        local = [(int(a), int(b)) for pos, a in enumerate(idxs) for b in idxs[pos + 1 :]]
        rng.shuffle(local)
        for a, b in local[: int(max_pos_per_id)]:
            pairs.append((int(a), int(b), 1.0, 1.0))
    for i in range(labels.shape[0]):
        neg_pool = all_idx[labels != labels[i]]
        if neg_pool.size <= 0:
            continue
        choose = rng.choice(neg_pool, size=min(int(random_neg_per_sample), int(neg_pool.size)), replace=False)
        for j in choose.tolist():
            a, b = (int(i), int(j)) if int(i) < int(j) else (int(j), int(i))
            pairs.append((a, b, 0.0, 0.0))
    uniq = {}
    for a, b, y, soft in pairs:
        uniq[(int(a), int(b))] = (int(a), int(b), float(y), float(soft))
    return list(uniq.values())


def _dedup_pairs(rows: Sequence[Tuple[int, int, float, float]]) -> List[Tuple[int, int, float, float]]:
    uniq = {}
    for a, b, y, soft in rows:
        uniq[(int(a), int(b))] = (int(a), int(b), float(y), float(soft))
    return list(uniq.values())


class PairFeatureDataset(Dataset):
    def __init__(
        self,
        image_cache: np.ndarray,
        pair_rows: Sequence[Tuple[int, int, float, float]],
    ) -> None:
        self.image_cache = torch.as_tensor(np.asarray(image_cache, dtype=np.float32))
        self.pair_rows = list(pair_rows)

    def __len__(self) -> int:
        return len(self.pair_rows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        i, j, y, soft = self.pair_rows[int(index)]
        return {
            "feat_a": self.image_cache[int(i)],
            "feat_b": self.image_cache[int(j)],
            "label": torch.tensor(float(y), dtype=torch.float32),
            "soft_label": torch.tensor(float(soft), dtype=torch.float32),
        }


def _collate(batch: Sequence[Mapping[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "feat_a": torch.stack([item["feat_a"] for item in batch], dim=0),
        "feat_b": torch.stack([item["feat_b"] for item in batch], dim=0),
        "label": torch.stack([item["label"] for item in batch], dim=0),
        "soft_label": torch.stack([item["soft_label"] for item in batch], dim=0),
    }


class PairCacheHead(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int = 512, hidden_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.image_proj = nn.Sequential(
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(embed_dim)),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(int(embed_dim) * 4 + 3),
            nn.Linear(int(embed_dim) * 4 + 3, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim // 2), 1),
        )

    def encode(self, feat: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.image_proj(feat), dim=1)

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        za = self.encode(feat_a)
        zb = self.encode(feat_b)
        dot = torch.sum(za * zb, dim=1, keepdim=True)
        l1 = torch.mean(torch.abs(za - zb), dim=1, keepdim=True)
        l2 = torch.mean((za - zb) ** 2, dim=1, keepdim=True)
        pair_feat = torch.cat([za, zb, torch.abs(za - zb), za * zb, dot, l1, l2], dim=1)
        logits = self.head(pair_feat).squeeze(1)
        return {"logits": logits, "prob": torch.sigmoid(logits), "za": za, "zb": zb}


def _focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * ((1.0 - p_t) ** gamma) * bce).mean()


@torch.no_grad()
def _score_pairs(model: PairCacheHead, image_cache: np.ndarray, pair_rows: Sequence[Tuple[int, int]], device: str, batch_size: int) -> np.ndarray:
    model.eval()
    feats = torch.as_tensor(np.asarray(image_cache, dtype=np.float32))
    scores = np.zeros((len(pair_rows),), dtype=np.float32)
    for start in range(0, len(pair_rows), int(batch_size)):
        batch = pair_rows[start : start + int(batch_size)]
        idx_a = [int(i) for i, _ in batch]
        idx_b = [int(j) for _, j in batch]
        out = model(feats[idx_a].to(device), feats[idx_b].to(device))
        scores[start : start + len(batch)] = out["prob"].detach().cpu().numpy().astype(np.float32)
    return scores


@torch.no_grad()
def _score_full_matrix(model: PairCacheHead, image_cache: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    n = int(image_cache.shape[0])
    pairs = [(int(i), int(j)) for i in range(n) for j in range(i + 1, n)]
    prob = _score_pairs(model, image_cache, pairs, device=device, batch_size=batch_size)
    sim = np.eye(n, dtype=np.float32)
    for (i, j), s in zip(pairs, prob.tolist()):
        sim[int(i), int(j)] = float(s)
        sim[int(j), int(i)] = float(s)
    return sim


def _val_pair_metrics_from_matrix(sim: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    mask = ~np.eye(labels.shape[0], dtype=bool)
    y_true = (labels[:, None] == labels[None, :])[mask].astype(np.int32)
    y_score = np.asarray(sim, dtype=np.float32)[mask]
    return {
        "pair_auroc": float(roc_auc_score(y_true, y_score)),
        "pair_ap": float(average_precision_score(y_true, y_score)),
        "positive_rate": float(np.mean(y_true)),
    }


def _build_filtered_graph(sim: np.ndarray, threshold: float, topk: int, asymmetric: bool) -> np.ndarray:
    score = np.asarray(sim, dtype=np.float32).copy()
    n = int(score.shape[0])
    np.fill_diagonal(score, 1.0)
    if int(topk) <= 0:
        out = np.where(score >= float(threshold), score, 0.0).astype(np.float32)
        np.fill_diagonal(out, 1.0)
        return out
    keep = np.zeros((n, n), dtype=bool)
    for i in range(n):
        row = score[i].copy()
        row[i] = -1.0
        order = np.argsort(row)[::-1]
        picked = [int(j) for j in order[: int(topk)] if float(row[j]) >= float(threshold)]
        keep[i, picked] = True
    if bool(asymmetric):
        edge_mask = keep | keep.T
    else:
        edge_mask = keep & keep.T
    out = np.where(edge_mask, score, 0.0).astype(np.float32)
    np.fill_diagonal(out, 1.0)
    return out


def _search_graph_params(sim: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    best: Optional[Dict[str, Any]] = None
    thresholds = [round(x, 2) for x in np.arange(0.30, 0.81, 0.05)]
    topks = [0, 2, 4, 6]
    backends = ["connected_components", "louvain", "louvain_split_cc"]
    asym_flags = [False, True]
    for thr in thresholds:
        for topk in topks:
            for asymmetric in asym_flags:
                filtered = _build_filtered_graph(sim, threshold=float(thr), topk=int(topk), asymmetric=bool(asymmetric))
                for backend in backends:
                    pred = _cluster_with_backend(
                        filtered,
                        backend=str(backend),
                        threshold=float(thr),
                        core_threshold=min(0.99, float(thr) + 0.10),
                        min_seed_size=4,
                    )
                    ari = float(adjusted_rand_score(labels, pred))
                    cluster_count = int(np.unique(pred).size)
                    _, counts = np.unique(pred, return_counts=True)
                    row = {
                        "threshold": float(thr),
                        "topk": int(topk),
                        "asymmetric": bool(asymmetric),
                        "backend": str(backend),
                        "ari_all": float(ari),
                        "cluster_count": int(cluster_count),
                        "singleton_ratio": float(np.mean(counts == 1)),
                        "largest_ratio": float(np.max(counts) / max(1, pred.size)),
                    }
                    if best is None or float(row["ari_all"]) > float(best["ari_all"]):
                        best = dict(row)
    assert best is not None
    return best


def _pairs_for_hard_mining(sim: np.ndarray, labels: np.ndarray, high_thr: float, low_thr: float, max_each: int) -> List[Tuple[int, int, float, float]]:
    n = int(sim.shape[0])
    fps: List[Tuple[int, int, float, float]] = []
    fns: List[Tuple[int, int, float, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            gt = float(int(labels[i]) == int(labels[j]))
            score = float(sim[i, j])
            if gt < 0.5 and score >= float(high_thr):
                fps.append((int(i), int(j), 0.0, 0.0))
            elif gt > 0.5 and score <= float(low_thr):
                fns.append((int(i), int(j), 1.0, 1.0))
    fps = sorted(fps, key=lambda x: -float(sim[x[0], x[1]]))[: int(max_each)]
    fns = sorted(fns, key=lambda x: float(sim[x[0], x[1]]))[: int(max_each)]
    return fps + fns


def _merge_submission(baseline_submission: str, image_to_cluster: Mapping[str, str], output_path: str) -> None:
    with open(baseline_submission, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    cluster_field = "cluster" if "cluster" in rows[0] else "cluster_id"
    for row in rows:
        image_id = str(row["image_id"])
        if image_id in image_to_cluster:
            row[cluster_field] = str(image_to_cluster[image_id])
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Lynx PairMatch student on cached image features with teacher pseudo labels")
    parser.add_argument("--root", type=str, default="./animal-clef-2026")
    parser.add_argument("--out-dir", type=str, default="./runs/lynx_pairmatch_v2_cache")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-run-dirs", type=str, default=",".join(DEFAULT_BASE_RUNS))
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--teacher-topk-train", type=int, default=24)
    parser.add_argument("--teacher-topk-val", type=int, default=32)
    parser.add_argument("--teacher-max-pairs", type=int, default=120000)
    parser.add_argument("--pseudo-pos-threshold", type=float, default=0.80)
    parser.add_argument("--pseudo-neg-threshold", type=float, default=0.10)
    parser.add_argument("--gt-max-pos-per-id", type=int, default=128)
    parser.add_argument("--gt-random-neg-per-sample", type=int, default=12)
    parser.add_argument("--hard-mine-high-threshold", type=float, default=0.80)
    parser.add_argument("--hard-mine-low-threshold", type=float, default=0.20)
    parser.add_argument("--hard-mine-max-each", type=int, default=4096)
    parser.add_argument("--soft-loss-weight", type=float, default=0.35)
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--score-batch-size", type=int, default=8192)
    parser.add_argument("--full-baseline-submission", type=str, default=BEST_LYNX_BASELINE)
    parser.add_argument("--disable-patch-desc", action="store_true")
    args = parser.parse_args()

    seed_everything(int(args.seed))
    device = args.device if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(args.out_dir, datetime.utcnow().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    base_run_dirs = [str(x).strip() for x in str(args.base_run_dirs).split(",") if str(x).strip()]
    dataset_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    identity_encoder = IdentityLabelEncoder(dataset_full.metadata["identity"])
    train_split = dataset_full.get_subset(dataset_full.df["split"] == "train")
    full_ds = train_split.get_subset(train_split.df["dataset"] == DATASET_NAME)
    train_ds, val_ds, split_info = split_train_cluster_val(full_ds, 0.15, seed=int(args.seed), cap_per_identity=32, min_per_identity=12)
    if val_ds is None:
        raise RuntimeError("Validation split is empty")

    rng = np.random.default_rng(int(args.seed))
    train_encoder_feats, train_patch_desc, train_records, train_labels = _extract_features_for_dataset(
        base_run_dirs=base_run_dirs,
        dataset=train_ds,
        dataset_name=DATASET_NAME,
        identity_encoder=identity_encoder,
        device=str(device),
    )
    val_encoder_feats, val_patch_desc, val_records, val_labels = _extract_features_for_dataset(
        base_run_dirs=base_run_dirs,
        dataset=val_ds,
        dataset_name=DATASET_NAME,
        identity_encoder=identity_encoder,
        device=str(device),
    )
    if bool(args.disable_patch_desc):
        train_patch_desc = None
        val_patch_desc = None
    train_image_cache = _build_image_cache(train_encoder_feats, train_patch_desc, train_records)
    val_image_cache = _build_image_cache(val_encoder_feats, val_patch_desc, val_records)

    train_encoder_sims = {name: np.asarray(feats @ feats.T, dtype=np.float32) for name, feats in train_encoder_feats.items()}
    val_encoder_sims = {name: np.asarray(feats @ feats.T, dtype=np.float32) for name, feats in val_encoder_feats.items()}
    if train_patch_desc is None:
        train_patch_sim = np.eye(len(train_records), dtype=np.float32)
        val_patch_sim = np.eye(len(val_records), dtype=np.float32)
    else:
        train_patch_sim = np.asarray(train_patch_desc @ train_patch_desc.T, dtype=np.float32)
        val_patch_sim = np.asarray(val_patch_desc @ val_patch_desc.T, dtype=np.float32)

    teacher_model, teacher_train_sim, teacher_train_debug = _fit_teacher(
        records=train_records,
        labels=train_labels,
        encoder_sims=train_encoder_sims,
        patch_sim=train_patch_sim,
        topk=int(args.teacher_topk_train),
        max_pairs=int(args.teacher_max_pairs),
        rng=rng,
    )
    _, teacher_val_sim, teacher_val_debug = _fit_teacher(
        records=val_records,
        labels=val_labels,
        encoder_sims=val_encoder_sims,
        patch_sim=val_patch_sim,
        topk=int(args.teacher_topk_val),
        max_pairs=min(80000, int(args.teacher_max_pairs)),
        rng=np.random.default_rng(int(args.seed) + 1),
    )
    teacher_val_pair_metrics = _val_pair_metrics_from_matrix(teacher_val_sim, val_labels)

    gt_pairs = _sample_gt_pairs(
        train_labels,
        max_pos_per_id=int(args.gt_max_pos_per_id),
        random_neg_per_sample=int(args.gt_random_neg_per_sample),
        seed=int(args.seed),
    )
    pseudo_pairs = _pairs_from_teacher_matrix(
        teacher_train_sim,
        train_labels,
        pos_threshold=float(args.pseudo_pos_threshold),
        neg_threshold=float(args.pseudo_neg_threshold),
    )
    train_pairs = _dedup_pairs(gt_pairs + pseudo_pairs)

    model = PairCacheHead(
        input_dim=int(train_image_cache.shape[1]),
        embed_dim=int(args.embed_dim),
        hidden_dim=int(args.hidden_dim),
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    best: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []
    hard_pairs: List[Tuple[int, int, float, float]] = []

    for epoch in range(1, int(args.epochs) + 1):
        epoch_pairs = _dedup_pairs(train_pairs + hard_pairs)
        loader = DataLoader(
            PairFeatureDataset(train_image_cache, epoch_pairs),
            batch_size=int(args.batch_size),
            shuffle=True,
            num_workers=0,
            collate_fn=_collate,
        )
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in loader:
            feat_a = batch["feat_a"].to(device)
            feat_b = batch["feat_b"].to(device)
            label = batch["label"].to(device)
            soft_label = batch["soft_label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(feat_a, feat_b)
            loss_gt = _focal_bce_with_logits(out["logits"], label, alpha=float(args.focal_alpha), gamma=float(args.focal_gamma))
            loss = loss_gt
            if float(args.soft_loss_weight) > 0.0:
                loss_soft = F.binary_cross_entropy_with_logits(out["logits"], soft_label)
                loss = loss + float(args.soft_loss_weight) * loss_soft
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

        val_sim = _score_full_matrix(model, val_image_cache, device=device, batch_size=int(args.score_batch_size))
        pair_metrics = _val_pair_metrics_from_matrix(val_sim, val_labels)
        best_graph = _search_graph_params(val_sim, val_labels)
        hard_pairs = _pairs_for_hard_mining(
            val_sim,
            val_labels,
            high_thr=float(args.hard_mine_high_threshold),
            low_thr=float(args.hard_mine_low_threshold),
            max_each=int(args.hard_mine_max_each),
        )
        row = {
            "epoch": int(epoch),
            "train_loss": float(total_loss / max(1, steps)),
            "pair_auroc": float(pair_metrics["pair_auroc"]),
            "pair_ap": float(pair_metrics["pair_ap"]),
            "graph_ari": float(best_graph["ari_all"]),
            "graph_threshold": float(best_graph["threshold"]),
            "graph_topk": int(best_graph["topk"]),
            "graph_asymmetric": bool(best_graph["asymmetric"]),
            "graph_backend": str(best_graph["backend"]),
            "graph_singleton_ratio": float(best_graph["singleton_ratio"]),
            "graph_largest_ratio": float(best_graph["largest_ratio"]),
            "hard_pair_count": int(len(hard_pairs)),
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if best is None or float(row["pair_auroc"]) > float(best["pair_auroc"]):
            best = dict(row)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "best": best,
                    "input_dim": int(train_image_cache.shape[1]),
                    "embed_dim": int(args.embed_dim),
                    "hidden_dim": int(args.hidden_dim),
                    "dropout": float(args.dropout),
                },
                os.path.join(run_dir, "lynx_pairmatch_v2_best.pth"),
            )

    pd.DataFrame(history).to_csv(os.path.join(run_dir, "train_history.csv"), index=False)
    ckpt = torch.load(os.path.join(run_dir, "lynx_pairmatch_v2_best.pth"), map_location="cpu")
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()

    val_sim = _score_full_matrix(model, val_image_cache, device=device, batch_size=int(args.score_batch_size))
    final_val_pair_metrics = _val_pair_metrics_from_matrix(val_sim, val_labels)
    best_graph = _search_graph_params(val_sim, val_labels)

    test_split = dataset_full.get_subset(dataset_full.df["split"] == "test")
    test_ds = test_split.get_subset(test_split.df["dataset"] == DATASET_NAME)
    test_encoder_feats, test_patch_desc, test_records, _ = _extract_features_for_dataset(
        base_run_dirs=base_run_dirs,
        dataset=test_ds,
        dataset_name=DATASET_NAME,
        identity_encoder=identity_encoder,
        device=str(device),
    )
    if bool(args.disable_patch_desc):
        test_patch_desc = None
    test_image_cache = _build_image_cache(test_encoder_feats, test_patch_desc, test_records)
    test_sim = _score_full_matrix(model, test_image_cache, device=device, batch_size=int(args.score_batch_size))
    filtered_test = _build_filtered_graph(
        test_sim,
        threshold=float(best_graph["threshold"]),
        topk=int(best_graph["topk"]),
        asymmetric=bool(best_graph["asymmetric"]),
    )
    pred_test = _cluster_with_backend(
        filtered_test,
        backend=str(best_graph["backend"]),
        threshold=float(best_graph["threshold"]),
        core_threshold=min(0.99, float(best_graph["threshold"]) + 0.10),
        min_seed_size=4,
    )
    _, counts = np.unique(pred_test, return_counts=True)
    pure_submission = os.path.join(run_dir, "submission_LynxID2025_pairmatch_v2.csv")
    with open(pure_submission, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id", "cluster"])
        writer.writeheader()
        for rec, lab in zip(test_records, pred_test.tolist()):
            writer.writerow({"image_id": str(rec["image_id"]), "cluster": f"{CLUSTER_PREFIX}{int(lab):04d}"})
    merged_submission = os.path.join(run_dir, "submission_lynx_pairmatch_v2_full.csv")
    _merge_submission(
        baseline_submission=str(args.full_baseline_submission),
        image_to_cluster={str(rec["image_id"]): f"{CLUSTER_PREFIX}{int(lab):04d}" for rec, lab in zip(test_records, pred_test.tolist())},
        output_path=merged_submission,
    )

    summary = {
        "run_dir": run_dir,
        "split_info": split_info,
        "teacher_train_debug": teacher_train_debug,
        "teacher_val_debug": teacher_val_debug,
        "teacher_val_pair_metrics": teacher_val_pair_metrics,
        "best_student": best,
        "final_val_pair_metrics": final_val_pair_metrics,
        "best_graph": best_graph,
        "test_cluster_summary": {
            "cluster_count": int(np.unique(pred_test).size),
            "singleton_ratio": float(np.mean(counts == 1)),
            "largest_cluster_ratio": float(np.max(counts) / max(1, pred_test.size)),
        },
        "pure_submission": pure_submission,
        "full_submission": merged_submission,
    }
    with open(os.path.join(run_dir, "lynx_pairmatch_v2_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
