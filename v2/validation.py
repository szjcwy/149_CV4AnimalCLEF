from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score
from torch.utils.data import DataLoader

from .clustering import query_expansion, run_constrained_hclust
from .losses import proto_nce_loss
from .memory import PrototypeMemory
from .utils import eps_to_similarity_threshold


def compute_proto_top1(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    prototype_memory: PrototypeMemory,
    device: str,
) -> Optional[float]:
    if val_loader is None:
        return None
    proto, proto_labels = prototype_memory.normalized_prototypes()
    if proto.shape[0] == 0:
        return None
    encoder.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            emb = F.normalize(encoder(imgs), dim=1)
            sims = torch.mm(emb, proto.t())
            pred = proto_labels[sims.argmax(dim=1)]
            correct += int((pred == labels).sum().item())
            total += int(labels.numel())
    if total == 0:
        return None
    return correct / float(total)


def compute_val_known_proto_nce(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    prototype_memory: PrototypeMemory,
    device: str,
    temperature: float,
) -> Optional[float]:
    if val_loader is None:
        return None
    encoder.eval()
    losses: List[float] = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            emb = encoder(imgs)
            losses.append(float(proto_nce_loss(emb, labels, prototype_memory, temperature=temperature).item()))
    if not losses:
        return None
    return float(np.mean(losses))


def compute_unified_val_gap(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    prototype_memory: PrototypeMemory,
    device: str,
    cluster_eps: float,
    qe_k: int,
    qe_alpha: float,
) -> Optional[float]:
    mean_gap, _ = compute_unified_val_gap_multi(
        encoder=encoder,
        val_loader=val_loader,
        prototype_memory=prototype_memory,
        device=device,
        cluster_eps_values=[cluster_eps],
        qe_k=qe_k,
        qe_alpha=qe_alpha,
    )
    return mean_gap


def compute_unified_val_gap_multi(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    prototype_memory: PrototypeMemory,
    device: str,
    cluster_eps_values: Sequence[float],
    qe_k: int,
    qe_alpha: float,
) -> Tuple[Optional[float], Dict[float, float]]:
    """Unified validation metric: ARI after constrained clustering on (prototypes + val samples)."""
    if val_loader is None:
        return None, {}
    proto, proto_labels = prototype_memory.normalized_prototypes()
    if proto.shape[0] == 0:
        return None, {}

    encoder.eval()
    all_feats: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            emb = F.normalize(encoder(imgs), dim=1).cpu().numpy()
            all_feats.append(emb)
            all_labels.append(np.array(labels.cpu().numpy(), dtype=int))

    if not all_feats:
        return None, {}
    val_feats = np.vstack(all_feats)
    val_gt = np.concatenate(all_labels)

    val_feats_qe = query_expansion(val_feats, k=qe_k, alpha=qe_alpha)
    proto_np = proto.detach().cpu().numpy()
    all_nodes = np.vstack([proto_np, val_feats_qe])
    sim = all_nodes.dot(all_nodes.T)

    anchor_ids = np.concatenate([
        proto_labels.detach().cpu().numpy().astype(int),
        -np.ones((val_feats_qe.shape[0],), dtype=int),
    ])
    eval_eps_unique = sorted(set(float(v) for v in cluster_eps_values))
    if not eval_eps_unique:
        return None, {}

    per_eps_scores: Dict[float, float] = {}
    for eps in eval_eps_unique:
        cluster_labels = run_constrained_hclust(
            sim,
            threshold=eps_to_similarity_threshold(eps),
            anchor_ids=anchor_ids,
        )
        sample_cluster_labels = cluster_labels[proto_np.shape[0]:]
        per_eps_scores[eps] = float(adjusted_rand_score(val_gt, sample_cluster_labels))

    mean_gap = float(np.mean(list(per_eps_scores.values()))) if per_eps_scores else None
    return mean_gap, per_eps_scores


def tune_eps_from_validation(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    prototype_memory: PrototypeMemory,
    eps_values: Sequence[float],
    k_candidates: Sequence[int],
    device: str,
    alpha: float = 0.5,
    mask_ratio: float = 0.0,
) -> Tuple[Optional[float], Optional[float], Optional[int]]:
    if val_loader is None:
        return None, None, None
    proto, proto_labels = prototype_memory.normalized_prototypes()
    if proto.shape[0] == 0:
        return None, None, None

    encoder.eval()
    all_feats: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            emb = F.normalize(encoder(imgs), dim=1).cpu().numpy()
            all_feats.append(emb)
            all_labels.append(np.array(labels.cpu().numpy(), dtype=int))

    if not all_feats or not k_candidates:
        return None, None, None
    raw_feats = np.vstack(all_feats)
    val_labels = np.concatenate(all_labels)

    best_eps: Optional[float] = None
    best_k: Optional[int] = None
    best_score: float = -1.0

    masked_proto_labels = proto_labels.detach().cpu().numpy().astype(int).copy()
    if mask_ratio > 0:
        unique_ids = np.unique(masked_proto_labels)
        n_mask = int(len(unique_ids) * mask_ratio)
        if n_mask > 0:
            rng = np.random.RandomState(42)
            mask_ids = rng.choice(unique_ids, n_mask, replace=False)
            mask_count = 0
            for vid in mask_ids:
                masked_proto_labels[masked_proto_labels == vid] = -1
                mask_count += 1
            print(f'      [Tuning] Masking {mask_count}/{len(unique_ids)} prototype IDs to simulate discovery.')

    for k in k_candidates:
        feats_qe = query_expansion(raw_feats, k=k, alpha=alpha)
        proto_np = proto.detach().cpu().numpy()
        all_nodes = np.vstack([proto_np, feats_qe])
        sim = all_nodes.dot(all_nodes.T)
        anchor_ids = np.concatenate([
            masked_proto_labels,
            -np.ones((feats_qe.shape[0],), dtype=int),
        ])
        for eps in eps_values:
            thr = eps_to_similarity_threshold(eps)
            clusters_all = run_constrained_hclust(sim, threshold=thr, anchor_ids=anchor_ids)
            clusters = clusters_all[proto_np.shape[0]:]
            n_clusters = len(np.unique(clusters))
            score = adjusted_rand_score(val_labels, clusters)
            if best_eps is None or score > best_score:
                best_eps = float(eps)
                best_k = int(k)
                best_score = score
            print(f'      k={k:2d}, eps={eps:.3f} -> clusters={n_clusters:4d}, ARI={score:.6f}')
        if best_eps is not None:
            print(f'   k={k:2d} -> best_ari={best_score:.6f} (at eps={best_eps:.3f})')

    return best_eps, best_score, best_k

__all__ = [
    'compute_proto_top1',
    'compute_val_known_proto_nce',
    'compute_unified_val_gap',
    'compute_unified_val_gap_multi',
    'tune_eps_from_validation',
]
