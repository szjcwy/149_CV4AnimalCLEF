import os
import gc
import io
import math
import json
import argparse
import random
import contextlib
from datetime import datetime
from typing import Any, Dict, List, Mapping, Sequence, Optional, Tuple
from scipy.cluster.hierarchy import linkage, fcluster
import scipy.spatial.distance as ssd
# Configure the HF mirror before importing libraries that may internally import
# huggingface_hub and freeze the endpoint at module-import time.
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HUGGINGFACE_CO_RESOLVE_ENDPOINT', 'https://hf-mirror.com')
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import timm
from timm.data import resolve_data_config
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch import amp
from transformers import AutoModel, AutoImageProcessor
from wildlife_datasets.datasets import AnimalCLEF2026
from warnings import filterwarnings
from local_rerank_v3 import LocalFeatureReranker, fuse_similarity_with_local_rerank
filterwarnings("ignore")

# Only apply backbone lr scaling on the MegaDescriptor (Salamander/SeaTurtle) datasets.
MEGADESCRIPTOR_DATASETS = {'SalamanderID2025', 'SeaTurtleID2022'}
# conda activate /data2/CL/conda_envs/ssls
#  cd /data2/CL/AnimalCLEF


def adjusted_rand_score(labels_true, labels_pred) -> float:
    true_arr = np.asarray(labels_true)
    pred_arr = np.asarray(labels_pred)
    if true_arr.shape[0] != pred_arr.shape[0]:
        raise ValueError('labels_true and labels_pred must have the same length')
    n = int(true_arr.shape[0])
    if n <= 1:
        return 1.0
    _, true_inv = np.unique(true_arr, return_inverse=True)
    _, pred_inv = np.unique(pred_arr, return_inverse=True)
    true_inv = true_inv.astype(np.int64, copy=False)
    pred_inv = pred_inv.astype(np.int64, copy=False)
    true_counts = np.bincount(true_inv).astype(np.int64, copy=False)
    pred_counts = np.bincount(pred_inv).astype(np.int64, copy=False)
    contingency = np.zeros((int(true_counts.shape[0]), int(pred_counts.shape[0])), dtype=np.int64)
    np.add.at(contingency, (true_inv, pred_inv), 1)

    def _comb2(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.int64)
        return arr * (arr - 1) // 2

    sum_comb = float(_comb2(contingency).sum())
    sum_true = float(_comb2(true_counts).sum())
    sum_pred = float(_comb2(pred_counts).sum())
    total = float(n * (n - 1) // 2)
    if total <= 0.0:
        return 1.0
    expected = (sum_true * sum_pred) / total
    max_index = 0.5 * (sum_true + sum_pred)
    denom = max_index - expected
    if abs(denom) <= 1e-12:
        return 1.0 if abs(sum_comb - expected) <= 1e-12 else 0.0
    return float((sum_comb - expected) / denom)

class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        # Weighted mean pooling as attention: focuses on more salient local regions
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1. / self.p)


class SubCenterArcFace(nn.Module):
    def __init__(self, num_classes: int, embedding_dim: int, k: int = 2, margin: float = 0.5, scale: float = 30.0):
        super().__init__()
        if num_classes <= 0:
            raise ValueError('SubCenterArcFace requires num_classes > 0')
        if k <= 0:
            raise ValueError('SubCenterArcFace requires k > 0')
        self.num_classes = int(num_classes)
        self.k = int(k)
        self.margin = float(margin)
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.randn(self.num_classes * self.k, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = F.normalize(embeddings, dim=1)
        weight = F.normalize(self.weight, dim=1)
        cosine = torch.matmul(feats, weight.t())
        cosine = cosine.view(-1, self.num_classes, self.k)
        cosine, _ = cosine.max(dim=2)
        if labels is None:
            return cosine * self.scale
        labels = labels.long()
        valid = labels >= 0
        if not torch.any(valid):
            return cosine * self.scale
        cos_m = math.cos(self.margin)
        sin_m = math.sin(self.margin)
        cos_t = cosine[valid, labels[valid]]
        sin_t = torch.sqrt(torch.clamp(1.0 - cos_t * cos_t, min=0.0))
        cos_t_m = cos_t * cos_m - sin_t * sin_m
        logits = cosine.clone()
        logits[valid, labels[valid]] = cos_t_m
        return logits * self.scale


def arcface_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    labels = labels.long()
    valid = labels >= 0
    if not torch.any(valid):
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], labels[valid])


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--root', type=str, default='./animal-clef-2026')
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr-grid', type=str, default='')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--embedding-dim', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--triplet-weight', type=float, default=0.0, help='Optional batch-hard triplet loss weight')
    parser.add_argument('--triplet-margin', type=float, default=0.2, help='Batch-hard triplet margin')
    parser.add_argument('--k', type=int, default=2, help='k for PKSampler')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--pin-memory', dest='pin_memory', action='store_true')
    parser.add_argument('--no-pin-memory', dest='pin_memory', action='store_false')
    parser.add_argument('--persistent-workers', dest='persistent_workers', action='store_true')
    parser.add_argument('--no-persistent-workers', dest='persistent_workers', action='store_false')
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--eval-qe-k', type=int, default=None, help='Override QE-k used during split-train epoch/lr evaluation')
    parser.add_argument('--eval-eps-values', type=str, default='', help='Override comma-separated eps values used during split-train epoch/lr evaluation')
    parser.add_argument('--eps-candidates', type=str, default='0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8')
    parser.add_argument('--save-submission', action='store_true')
    parser.add_argument('--backbone-freeze-epochs', type=int, default=5)
    parser.add_argument('--final-min-epochs', type=int, default=0)
    parser.add_argument('--final-min-extra-after-unfreeze', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    # default to saving submission without requiring an explicit flag
    parser.set_defaults(save_submission=True)
    parser.add_argument('--out-dir', type=str, default='./runs/v3')
    parser.add_argument('--debug-dir', type=str, default='')
    parser.add_argument('--debug-save-json', dest='debug_save_json', action='store_true')
    parser.add_argument('--no-debug-save-json', dest='debug_save_json', action='store_false')
    parser.add_argument('--debug-save-npz', action='store_true')
    parser.add_argument('--debug-save-interval', type=int, default=1)
    parser.add_argument('--log-every', type=int, default=5)
    parser.add_argument('--eval-exemplar-refresh', type=int, default=15, help='Refresh eval exemplar bank every N epochs')
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--val-frac', type=float, default=0.15)
    parser.add_argument('--ema-momentum', type=float, default=0.95, help='EMA momentum for prototype updates')
    parser.add_argument('--arcface-margin', type=float, default=0.5, help='ArcFace angular margin (radians)')
    parser.add_argument('--arcface-scale', type=float, default=30.0, help='ArcFace feature scale')
    parser.add_argument('--arcface-subcenters', type=int, default=2, help='Subcenter count per class')
    parser.add_argument('--val-known-k', type=int, default=2, help='Min samples per ID for val_known')
    # QE params
    parser.add_argument('--qe-k-candidates', type=str, default='3,5,10', help='QE neighbors tuning grid')
    parser.add_argument('--qe-alpha', type=float, default=0.5, help='QE fusion coefficient')
    parser.add_argument('--kr-k1', type=int, default=20, help='k-reciprocal primary neighborhood')
    parser.add_argument('--kr-k2', type=int, default=6, help='k-reciprocal query expansion neighborhood')
    parser.add_argument('--kr-lambda', type=float, default=0.3, help='k-reciprocal blend weight with original distance')
    parser.add_argument('--test-structure-topk', type=int, default=10, help='Top-k neighbors used in unsupervised test stability scoring')
    parser.add_argument('--graph-cluster-enable', action='store_true', help='Enable confidence-graph clustering backend candidate during test-time selection')
    parser.add_argument('--graph-topk', type=int, default=12, help='Top-k neighbors used to build the confidence graph')
    parser.add_argument('--graph-min-confidence', type=float, default=0.18, help='Minimum edge confidence kept in the confidence graph')
    parser.add_argument('--graph-sample-threshold-offset', type=float, default=0.05, help='Relaxation applied to sample edge threshold in confidence graph clustering')
    parser.add_argument('--graph-proto-threshold-offset', type=float, default=0.02, help='Relaxation applied to proto edge threshold in confidence graph clustering')
    parser.add_argument('--tta-enable', action='store_true', help='Enable one-round test-time adaptation on high-confidence pseudo-labels')
    parser.add_argument('--tta-datasets', type=str, default='TexasHornedLizards', help='Comma-separated datasets allowed to use test-time adaptation')
    parser.add_argument('--tta-epochs', type=int, default=1, help='Number of epochs for lightweight test-time adaptation')
    parser.add_argument('--tta-lr', type=float, default=1e-4, help='Learning rate for test-time adaptation')
    parser.add_argument('--tta-batch-size', type=int, default=16, help='Batch size for test-time adaptation')
    parser.add_argument('--tta-min-cluster-size', type=int, default=2, help='Minimum pseudo cluster size used in test-time adaptation')
    parser.add_argument('--tta-max-cluster-size', type=int, default=8, help='Maximum pseudo cluster size used in test-time adaptation')
    parser.add_argument('--tta-min-confidence', type=float, default=0.62, help='Minimum pseudo cluster confidence used in test-time adaptation')
    parser.add_argument('--tta-freeze-mode', type=str, default='head_only', choices=['head_only', 'last_stage', 'full_encoder'], help='Parameter unfreezing strategy for test-time adaptation')
    parser.add_argument('--tta-head-lr', type=float, default=1e-4, help='Learning rate for TTA head/projection parameters')
    parser.add_argument('--tta-backbone-lr', type=float, default=1e-5, help='Learning rate for TTA last-stage backbone parameters')
    parser.add_argument('--tta-use-hard-pairs', action='store_true', help='Use Texas hard positive pairs as supplemental pair-level constraints during TTA')
    parser.add_argument('--tta-hard-pair-weight', type=float, default=0.15, help='Weight for supplemental hard-pair positive loss during TTA')
    parser.add_argument('--gem-p', type=float, default=1.0, help='GeM pooling power (1.0 = AvgPool, >1 = Focal Attention)')
    parser.add_argument('--rerank-backend', type=str, default='none', choices=['none', 'aliked_lightglue'])
    parser.add_argument('--rerank-topk', type=int, default=20)
    parser.add_argument('--rerank-topid', type=int, default=5)
    parser.add_argument('--rerank-alpha-ss', type=float, default=0.30)
    parser.add_argument('--rerank-alpha-id', type=float, default=0.20)
    parser.add_argument('--identity-local-agg', type=str, default='top3_mean', choices=['top1', 'top3_mean', 'trimmed_mean'])
    parser.add_argument('--identity-local-topk', type=int, default=3)
    parser.add_argument('--rerank-id-margin-low', type=float, default=0.03)
    parser.add_argument('--rerank-id-margin-high', type=float, default=0.10)
    parser.add_argument('--rerank-id-top1-low-scale', type=float, default=0.50)
    parser.add_argument('--rerank-id-top1-high-boost', type=float, default=1.25)
    parser.add_argument('--rerank-id-non-top1-scale', type=float, default=0.0)
    parser.add_argument('--rerank-min-matches', type=int, default=12)
    parser.add_argument('--rerank-image-size', type=int, default=512)
    parser.add_argument('--rerank-image-cache-size', type=int, default=512)
    parser.add_argument('--rerank-disable-cache', action='store_true')
    parser.add_argument('--exemplar-max-representatives', type=int, default=6)
    parser.add_argument('--rescue-max-cluster-size', type=int, default=2)
    parser.add_argument('--rescue-proto-threshold', type=float, default=0.68)
    parser.add_argument('--rescue-proto-margin', type=float, default=0.12)
    parser.add_argument('--rescue-consistency', type=float, default=1.0)
    parser.add_argument('--prototype-first-route', action='store_true')
    parser.add_argument('--prototype-first-threshold', type=float, default=0.60)
    parser.add_argument('--prototype-first-margin', type=float, default=0.08)
    parser.add_argument('--discovery-cluster-backend', type=str, default='average_link', choices=['single_link', 'average_link'])
    parser.add_argument('--discovery-mutual-topk', type=int, default=0)
    parser.add_argument('--discovery-min-sim', type=float, default=0.0)
    parser.set_defaults(pin_memory=True, persistent_workers=True, debug_save_json=True, debug_save_npz=False)


def eps_to_similarity_threshold(eps: float) -> float:
    # Keep eps semantics from previous DBSCAN-like config and map to cosine-sim threshold.
    return float(np.clip(1.0 - float(eps), 0.0, 1.0))


def _mutual_topk_pairs_np(similarity: np.ndarray, topk: int) -> List[Tuple[int, int]]:
    n = int(similarity.shape[0])
    if n <= 1 or topk <= 0:
        return []
    candidate_count = min(topk + 1, n)
    order = np.argsort(similarity, axis=1)[:, -candidate_count:]
    neighbors: List[set] = []
    for i in range(n):
        items = [int(j) for j in order[i].tolist() if int(j) != i]
        if len(items) > topk:
            items = items[-topk:]
        neighbors.append(set(items))
    pairs: List[Tuple[int, int]] = []
    for i in range(n):
        for j in neighbors[i]:
            if i < j and i in neighbors[j]:
                pairs.append((i, j))
    return pairs


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_hf_endpoint(endpoint: Optional[str]) -> str:
    resolved = str(endpoint or os.environ.get('HF_ENDPOINT') or 'https://hf-mirror.com').rstrip('/')
    os.environ['HF_ENDPOINT'] = resolved
    os.environ['HUGGINGFACE_CO_RESOLVE_ENDPOINT'] = resolved
    url_template = f'{resolved}/{{repo_id}}/resolve/{{revision}}/{{filename}}'
    try:
        from huggingface_hub import constants as hf_constants

        hf_constants.ENDPOINT = resolved
        if hasattr(hf_constants, 'HUGGINGFACE_CO_URL_TEMPLATE'):
            hf_constants.HUGGINGFACE_CO_URL_TEMPLATE = url_template
    except Exception:
        pass
    try:
        import huggingface_hub.file_download as hf_file_download

        if hasattr(hf_file_download, 'ENDPOINT'):
            hf_file_download.ENDPOINT = resolved
        if hasattr(hf_file_download, 'HUGGINGFACE_CO_URL_TEMPLATE'):
            hf_file_download.HUGGINGFACE_CO_URL_TEMPLATE = url_template
    except Exception:
        pass
    try:
        import transformers.utils.hub as tf_hub

        if hasattr(tf_hub, 'HUGGINGFACE_CO_RESOLVE_ENDPOINT'):
            tf_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT = resolved
    except Exception:
        pass
    return resolved


def _should_save_debug_json(args) -> bool:
    return bool(getattr(args, 'debug_save_json', False))


def _should_save_debug_npz(args) -> bool:
    return bool(getattr(args, 'debug_save_npz', False))


def _default_debug_dir(args, dataset_name: str) -> str:
    root = getattr(args, 'debug_dir', '') or os.path.join(getattr(args, 'out_dir', '.'), 'debug_runs')
    run_stamp = getattr(args, '_debug_run_stamp', None)
    if not run_stamp:
        run_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        setattr(args, '_debug_run_stamp', run_stamp)
    return os.path.join(root, str(dataset_name), run_stamp)


def _ensure_debug_dir(args, dataset_name: str) -> str:
    cache = getattr(args, '_debug_dir_cache', None)
    if cache is None:
        cache = {}
        setattr(args, '_debug_dir_cache', cache)
    if dataset_name not in cache:
        debug_dir = _default_debug_dir(args, dataset_name)
        os.makedirs(debug_dir, exist_ok=True)
        cache[dataset_name] = debug_dir
    return cache[dataset_name]


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _append_jsonl(path: str, record: Mapping[str, Any]) -> None:
    with open(path, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(_json_ready(dict(record)), ensure_ascii=True) + '\n')


def _save_debug_json(args, dataset_name: str, filename: str, record: Mapping[str, Any]) -> None:
    if not _should_save_debug_json(args):
        return
    debug_dir = _ensure_debug_dir(args, dataset_name)
    payload = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        **dict(record),
    }
    _append_jsonl(os.path.join(debug_dir, filename), payload)


def _save_debug_npz(args, dataset_name: str, filename: str, **arrays: Any) -> None:
    if not _should_save_debug_npz(args):
        return
    debug_dir = _ensure_debug_dir(args, dataset_name)
    np.savez_compressed(os.path.join(debug_dir, filename), **arrays)


def _save_debug_clusters_csv(args, dataset_name: str, image_ids: Sequence[Any], labels: Sequence[Any]) -> None:
    if not _should_save_debug_json(args):
        return
    debug_dir = _ensure_debug_dir(args, dataset_name)
    pd.DataFrame({'image_id': list(image_ids), 'cluster': list(labels)}).to_csv(
        os.path.join(debug_dir, 'final_cluster_labels.csv'),
        index=False,
    )


def _topk_similarity_snapshot(similarity: np.ndarray, topk: int) -> Dict[str, np.ndarray]:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n == 0 or topk <= 0:
        return {
            'indices': np.zeros((n, 0), dtype=np.int32),
            'scores': np.zeros((n, 0), dtype=np.float32),
        }
    keep = int(min(max(1, topk), max(1, n - 1)))
    order = np.argsort(sim, axis=1)[:, -(keep + 1):][:, ::-1]
    self_mask = order != np.arange(n)[:, None]
    filtered = np.where(self_mask, order, -1)
    indices = np.full((n, keep), -1, dtype=np.int32)
    scores = np.full((n, keep), np.nan, dtype=np.float32)
    for i in range(n):
        row = filtered[i]
        row = row[row >= 0][:keep]
        if row.size > 0:
            indices[i, :row.size] = row.astype(np.int32)
            scores[i, :row.size] = sim[i, row].astype(np.float32)
    return {'indices': indices, 'scores': scores}


def _parse_dataset_name_set(value: str) -> set:
    return {str(x).strip() for x in str(value or '').split(',') if str(x).strip()}


def _effective_runtime_config(
    *,
    route: Optional[str],
    discovery_cluster_backend: Any,
    discovery_mutual_topk: Any,
    rerank_alpha_ss: Any,
    rerank_alpha_id: Any,
) -> Dict[str, Any]:
    return {
        'effective_route': None if route is None else str(route),
        'effective_discovery_cluster_backend': str(discovery_cluster_backend),
        'effective_discovery_mutual_topk': int(discovery_mutual_topk),
        'effective_rerank_alpha_ss': float(rerank_alpha_ss),
        'effective_rerank_alpha_id': float(rerank_alpha_id),
    }


def _print_effective_runtime_config(prefix: str, config: Mapping[str, Any]) -> None:
    print(
        f'  {prefix} Params -> '
        f'route={config.get("effective_route", "n/a")} | '
        f'backend={config.get("effective_discovery_cluster_backend")} | '
        f'mutual_topk={int(config.get("effective_discovery_mutual_topk", 0))} | '
        f'alpha_ss={float(config.get("effective_rerank_alpha_ss", 0.0)):.2f} | '
        f'alpha_id={float(config.get("effective_rerank_alpha_id", 0.0)):.2f}'
    )


def _amp_enabled(device: str, use_amp: bool) -> bool:
    return bool(use_amp and 'cuda' in str(device) and torch.cuda.is_available())


def _make_grad_scaler(device: str, use_amp: bool):
    enabled = _amp_enabled(device, use_amp)
    grad_scaler_cls = getattr(amp, 'GradScaler', None)
    if grad_scaler_cls is not None:
        return grad_scaler_cls(enabled=enabled)
    cuda_amp = getattr(torch.cuda, 'amp', None)
    if cuda_amp is not None and hasattr(cuda_amp, 'GradScaler'):
        return cuda_amp.GradScaler(enabled=enabled)
    return None


def _autocast_context(device: str, use_amp: bool):
    if not _amp_enabled(device, use_amp):
        return contextlib.nullcontext()
    autocast_fn = getattr(amp, 'autocast', None)
    if autocast_fn is not None:
        try:
            return autocast_fn(device_type='cuda')
        except TypeError:
            return autocast_fn()
    cuda_amp = getattr(torch.cuda, 'amp', None)
    if cuda_amp is not None and hasattr(cuda_amp, 'autocast'):
        return cuda_amp.autocast()
    return contextlib.nullcontext()


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class PrototypeMemory:
    def __init__(
        self,
        active_labels: Sequence[int],
        embedding_dim: int,
        momentum: float,
        device: str,
    ):
        uniq = sorted(set(int(x) for x in active_labels if int(x) >= 0))
        if not uniq:
            raise ValueError('PrototypeMemory requires at least one active label')
        self.active_labels = torch.tensor(uniq, dtype=torch.long, device=device)
        self.momentum = float(momentum)
        self.device = device
        self.slot_by_label: Dict[int, int] = {int(lbl): i for i, lbl in enumerate(uniq)}
        max_label = int(max(uniq))
        self.label_to_slot = torch.full((max_label + 1,), -1, dtype=torch.long, device=device)
        self.label_to_slot[self.active_labels] = torch.arange(len(uniq), device=device, dtype=torch.long)
        self.prototypes = torch.zeros((len(uniq), embedding_dim), dtype=torch.float32, device=device)
        self.initialized = torch.zeros((len(uniq),), dtype=torch.bool, device=device)

    def clone(self) -> 'PrototypeMemory':
        cp = PrototypeMemory(self.active_labels.tolist(), self.prototypes.shape[1], self.momentum, self.device)
        cp.prototypes = self.prototypes.clone()
        cp.initialized = self.initialized.clone()
        return cp

    def state_dict(self) -> dict:
        return {
            'active_labels': self.active_labels.detach().cpu().clone(),
            'prototypes': self.prototypes.detach().cpu().clone(),
            'initialized': self.initialized.detach().cpu().clone(),
            'momentum': self.momentum,
        }

    @classmethod
    def from_state_dict(cls, state: dict, device: str) -> 'PrototypeMemory':
        active_labels = state['active_labels'].tolist()
        prototypes = state['prototypes']
        momentum = float(state.get('momentum', 0.95))
        pm = cls(
            active_labels=active_labels,
            embedding_dim=int(prototypes.shape[1]),
            momentum=momentum,
            device=device,
        )
        pm.prototypes = prototypes.to(device)
        pm.initialized = state['initialized'].to(device).bool()
        max_label = int(max(active_labels))
        pm.label_to_slot = torch.full((max_label + 1,), -1, dtype=torch.long, device=device)
        pm.label_to_slot[pm.active_labels] = torch.arange(len(pm.active_labels), device=device, dtype=torch.long)
        return pm

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        features = F.normalize(features.detach(), dim=1)
        labels = labels.detach().long()
        if labels.numel() == 0:
            return
        max_label = int(self.label_to_slot.shape[0]) - 1
        in_range = (labels >= 0) & (labels <= max_label)
        if not torch.any(in_range):
            return
        safe_labels = labels[in_range]
        safe_features = features[in_range]
        slots = self.label_to_slot[safe_labels]
        valid = slots >= 0
        if not torch.any(valid):
            return
        slots = slots[valid]
        safe_features = safe_features[valid]

        proto_sums = torch.zeros_like(self.prototypes)
        proto_counts = torch.zeros((self.prototypes.shape[0],), dtype=safe_features.dtype, device=safe_features.device)
        proto_sums.scatter_add_(0, slots.unsqueeze(1).expand(-1, safe_features.shape[1]), safe_features)
        proto_counts.scatter_add_(0, slots, torch.ones_like(slots, dtype=safe_features.dtype))

        active_slots = proto_counts > 0
        if not torch.any(active_slots):
            return
        active_idx = active_slots.nonzero(as_tuple=False).squeeze(1)
        batch_proto = proto_sums[active_slots] / proto_counts[active_slots].unsqueeze(1).clamp_min(1e-12)
        batch_proto = F.normalize(batch_proto, dim=1)

        already_init = self.initialized[active_slots]
        if torch.any(already_init):
            mixed = self.momentum * self.prototypes[active_slots][already_init] + (1.0 - self.momentum) * batch_proto[already_init]
            self.prototypes[active_idx[already_init]] = F.normalize(mixed, dim=1)
        if torch.any(~already_init):
            self.prototypes[active_idx[~already_init]] = batch_proto[~already_init]
            self.initialized[active_idx[~already_init]] = True

    def logits(self, features: torch.Tensor, temperature: float) -> Tuple[torch.Tensor, torch.Tensor]:
        valid_mask = self.initialized
        if not torch.any(valid_mask):
            raise RuntimeError('PrototypeMemory has no initialized prototypes yet')
        proto = self.prototypes[valid_mask]
        labels = self.active_labels[valid_mask]
        feats = F.normalize(features, dim=1)
        logits = torch.matmul(feats, proto.t()) / temperature
        return logits, labels

    def label_to_col(self, labels: torch.Tensor) -> torch.Tensor:
        valid_mask = self.initialized
        if not torch.any(valid_mask):
            return torch.full_like(labels, -1, dtype=torch.long)
        max_label = int(self.label_to_slot.shape[0]) - 1
        in_range = (labels >= 0) & (labels <= max_label)
        safe = labels.clone()
        safe[~in_range] = 0
        slots = self.label_to_slot[safe]
        slots = torch.where(in_range, slots, torch.full_like(slots, -1, dtype=torch.long))
        slot_to_col = torch.full_like(self.initialized, -1, dtype=torch.long)
        slot_to_col[valid_mask] = torch.arange(int(valid_mask.sum()), device=labels.device, dtype=torch.long)
        return slot_to_col[slots]

    def normalized_prototypes(self) -> Tuple[torch.Tensor, torch.Tensor]:
        valid_mask = self.initialized
        proto = self.prototypes[valid_mask]
        labels = self.active_labels[valid_mask]
        return proto, labels


def proto_nce_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototype_memory: PrototypeMemory,
    temperature: float,
) -> torch.Tensor:
    logits, _ = prototype_memory.logits(features, temperature=temperature)
    target_idx = prototype_memory.label_to_col(labels)
    valid = target_idx >= 0
    if not torch.any(valid):
        return features.sum() * 0.0
    return F.cross_entropy(logits[valid], target_idx[valid])


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if features.ndim != 2 or labels.ndim != 1 or features.shape[0] != labels.shape[0]:
        raise ValueError('supervised_contrastive_loss expects features [N, D] and labels [N]')
    if features.shape[0] <= 1:
        return features.sum() * 0.0
    feats = F.normalize(features, dim=1)
    logits = torch.matmul(feats, feats.t()) / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    labels = labels.view(-1, 1)
    positive_mask = torch.eq(labels, labels.t())
    self_mask = torch.eye(features.shape[0], device=features.device, dtype=torch.bool)
    positive_mask = positive_mask & (~self_mask)
    if not torch.any(positive_mask):
        return features.sum() * 0.0
    exp_logits = torch.exp(logits) * (~self_mask)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positive_counts = positive_mask.sum(dim=1)
    valid = positive_counts > 0
    if not torch.any(valid):
        return features.sum() * 0.0
    mean_log_prob_pos = (log_prob * positive_mask).sum(dim=1) / positive_counts.clamp_min(1)
    loss = -mean_log_prob_pos[valid].mean()
    return loss


def _constrained_union_find_clustering(
    similarity: np.ndarray,
    sim_threshold: float,
    anchor_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Constrained hierarchical clustering via descending-similarity agglomeration.

    This is a single-link approximation that still enforces the required cannot-link
    constraint: clusters containing different known anchors cannot be merged.
    """
    n = similarity.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=int)
    parent = np.arange(n, dtype=int)
    rank = np.zeros(n, dtype=int)
    cluster_anchor = np.full(n, -1, dtype=int)
    if anchor_ids is not None and len(anchor_ids) == n:
        cluster_anchor[:] = anchor_ids.astype(int)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        ax, ay = cluster_anchor[rx], cluster_anchor[ry]
        # Only block if both clusters have different known anchors
        if ax != -1 and ay != -1 and ax != ay:
            return
        
        if rank[rx] < rank[ry]:
            rx, ry = ry, rx
        parent[ry] = rx
        if rank[rx] == rank[ry]:
            rank[rx] += 1
        # Update anchor: if one has an anchor, the merged root inherits it
        if ax == -1 and ay != -1:
            cluster_anchor[rx] = ay

    tri_i, tri_j = np.triu_indices(n, k=1)
    pair_sims = similarity[tri_i, tri_j]
    valid = np.where(pair_sims >= sim_threshold)[0]
    if valid.size == 0:
        return np.arange(n, dtype=int)
    order = valid[np.argsort(pair_sims[valid])[::-1]]
    for idx in order:
        union(int(tri_i[idx]), int(tri_j[idx]))

    roots = np.array([find(i) for i in range(n)], dtype=int)
    _, relabeled = np.unique(roots, return_inverse=True)
    return relabeled.astype(int)


def run_constrained_hclust(similarity: np.ndarray, threshold: float, anchor_ids: Optional[np.ndarray] = None) -> np.ndarray:
    if similarity.size == 0:
        return np.zeros((0,), dtype=int)
    return _constrained_union_find_clustering(similarity, sim_threshold=float(threshold), anchor_ids=anchor_ids)


def parse_float_list(value: str) -> List[float]:
    if not value:
        return []
    parts = [v.strip() for v in value.split(',') if v.strip()]
    parsed: List[float] = []
    for p in parts:
        try:
            parsed.append(float(p))
        except ValueError:
            continue
    return parsed


def select_eval_eps_triplet(eps_values: Sequence[float]) -> List[float]:
    """Pick three eval eps at 1/4, 2/4, 3/4 positions of sorted candidates."""
    if not eps_values:
        return []
    vals = sorted(float(v) for v in eps_values)
    n = len(vals)
    if n <= 3:
        return vals

    raw_indices = [
        int(round((n - 1) * 0.25)),
        int(round((n - 1) * 0.50)),
        int(round((n - 1) * 0.75)),
    ]
    picked_idx: List[int] = []
    for idx in raw_indices:
        idx = max(0, min(n - 1, idx))
        if idx not in picked_idx:
            picked_idx.append(idx)

    target = min(3, n)
    if len(picked_idx) < target:
        center = (n - 1) / 2.0
        remaining = [i for i in range(n) if i not in picked_idx]
        remaining.sort(key=lambda i: (abs(i - center), i))
        for idx in remaining:
            picked_idx.append(idx)
            if len(picked_idx) >= target:
                break

    picked_idx.sort()
    return [vals[i] for i in picked_idx]


class IdentityLabelEncoder:
    def __init__(self, identities: Sequence[str]):
        self.identity_to_label = {}
        self.label_to_identity: List[str] = []
        for identity in identities:
            canon = self._canonical(identity)
            if canon not in self.identity_to_label:
                self.identity_to_label[canon] = len(self.label_to_identity)
                self.label_to_identity.append(canon)

    @staticmethod
    def _canonical(value: Optional[str]) -> str:
        if pd.isna(value):
            return ''
        return str(value)

    def encode(self, value: Optional[str]) -> int:
        return self.identity_to_label.get(self._canonical(value), -1)

    def encode_series(self, identities: Sequence[str]) -> np.ndarray:
        return np.array([self.encode(identity) for identity in identities], dtype=int)

    def decode(self, label: int) -> str:
        if 0 <= label < len(self.label_to_identity):
            return self.label_to_identity[label]
        return ''


def make_eval_identity_encoder(train_ids: Sequence[str], all_ids: Sequence[str]) -> IdentityLabelEncoder:
    train_list = [IdentityLabelEncoder._canonical(x) for x in train_ids]
    all_list = [IdentityLabelEncoder._canonical(x) for x in all_ids]
    return IdentityLabelEncoder(train_list + all_list)


class WildlifeTorchDataset(Dataset):
    def __init__(
        self,
        wl_dataset,
        transform=None,
        identity_encoder: Optional[IdentityLabelEncoder] = None,
        image_preprocess=None,
        return_record: bool = False,
    ):
        self.ds = wl_dataset
        self.transform = transform
        self.image_preprocess = image_preprocess
        self.return_record = bool(return_record)
        ids = self.ds.metadata['identity'].fillna('').astype(str).tolist()
        self.records = self.ds.metadata.reset_index(drop=True).to_dict('records')
        if identity_encoder is None:
            identity_encoder = IdentityLabelEncoder(ids)
        self.identity_encoder = identity_encoder
        self.labels = identity_encoder.encode_series(ids)
        self.identity_strings = ids

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        img = sample[0] if isinstance(sample, (list, tuple)) else sample
        if isinstance(img, torch.Tensor):
            img_t = img
        else:
            if self.image_preprocess is not None:
                img = self.image_preprocess(img, self.records[int(idx)])
            if self.transform is not None:
                img_t = self.transform(img)
            else:
                img_t = T.ToTensor()(img)
        label = int(self.labels[idx])
        if self.return_record:
            return img_t, label, {'orientation': str(self.records[int(idx)].get('orientation', ''))}
        return img_t, label


class PseudoLabelImageDataset(Dataset):
    def __init__(self, root: str, records: Sequence[Mapping[str, Any]], labels: Sequence[int], transform: T.Compose):
        self.root = str(root)
        self.records = list(records)
        self.labels = np.asarray(labels, dtype=int)
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.records))

    def __getitem__(self, idx: int):
        record = self.records[int(idx)]
        rel_path = str(record.get('path', ''))
        path = rel_path if os.path.isabs(rel_path) else os.path.join(self.root, rel_path)
        with Image.open(path) as img:
            image = img.convert('RGB')
        return self.transform(image), int(self.labels[int(idx)]), int(idx)


class RandomDownsampleUpsample:
    def __init__(self, p: float = 0.0, min_scale: float = 0.5):
        self.p = float(max(0.0, min(1.0, p)))
        self.min_scale = float(max(0.1, min(1.0, min_scale)))

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.p <= 0.0 or random.random() >= self.p:
            return image
        width, height = image.size
        if width <= 1 or height <= 1:
            return image
        scale = random.uniform(self.min_scale, 0.95)
        down_w = max(1, int(round(width * scale)))
        down_h = max(1, int(round(height * scale)))
        degraded = image.resize((down_w, down_h), Image.BILINEAR)
        return degraded.resize((width, height), Image.BILINEAR)


class RandomJpegCompression:
    def __init__(self, p: float = 0.0, quality_min: int = 35, quality_max: int = 85):
        self.p = float(max(0.0, min(1.0, p)))
        self.quality_min = int(max(5, min(100, quality_min)))
        self.quality_max = int(max(self.quality_min, min(100, quality_max)))

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.p <= 0.0 or random.random() >= self.p:
            return image
        buffer = io.BytesIO()
        quality = random.randint(self.quality_min, self.quality_max)
        image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as degraded:
            return degraded.convert(image.mode)


class ResizePadToSquare:
    def __init__(self, output_size: int):
        self.output_size = int(max(8, output_size))

    def __call__(self, image: Image.Image) -> Image.Image:
        image = image.convert('RGB')
        width, height = image.size
        if width <= 0 or height <= 0:
            return image.resize((self.output_size, self.output_size), Image.BILINEAR)
        scale = float(self.output_size) / float(max(width, height))
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        resized = image.resize((new_w, new_h), Image.BILINEAR)
        bg_color = tuple(int(x) for x in np.asarray(image.resize((16, 16), Image.BILINEAR), dtype=np.uint8).reshape(-1, 3).mean(axis=0))
        canvas = Image.new('RGB', (self.output_size, self.output_size), color=bg_color)
        offset = ((self.output_size - new_w) // 2, (self.output_size - new_h) // 2)
        canvas.paste(resized, offset)
        return canvas


def _canonicalize_orientation(image: Image.Image, orientation: str) -> Image.Image:
    orientation_key = str(orientation or '').strip().lower()
    if orientation_key == 'right':
        return image.rotate(90, expand=True)
    if orientation_key == 'left':
        return image.rotate(-90, expand=True)
    if orientation_key == 'bottom':
        return image.rotate(180, expand=True)
    return image


class AnimalCLEFRecordImagePreprocessor:
    def __init__(
        self,
        dataset_name: str,
        canonicalize_orientation: bool = False,
        preserve_aspect_ratio: bool = False,
    ) -> None:
        self.dataset_name = str(dataset_name)
        self.canonicalize_orientation = bool(canonicalize_orientation)
        self.preserve_aspect_ratio = bool(preserve_aspect_ratio)

    def __call__(self, image: Image.Image, record: Optional[Mapping[str, Any]] = None) -> Image.Image:
        out = image.convert('RGB')
        record = dict(record or {})
        if self.canonicalize_orientation:
            if self.dataset_name == 'SalamanderID2025':
                out = _canonicalize_orientation(out, str(record.get('orientation', '')))
        if self.preserve_aspect_ratio:
            bg_color = tuple(
                int(x) for x in np.asarray(out.resize((16, 16), Image.BILINEAR), dtype=np.uint8).reshape(-1, 3).mean(axis=0)
            )
            width, height = out.size
            side = max(width, height)
            canvas = Image.new('RGB', (side, side), color=bg_color)
            canvas.paste(out, ((side - width) // 2, (side - height) // 2))
            out = canvas
        return out


def build_record_image_preprocess(
    dataset_name: str,
    *,
    canonicalize_orientation: bool = False,
    preserve_aspect_ratio: bool = False,
):
    if not bool(canonicalize_orientation) and not bool(preserve_aspect_ratio):
        return None
    return AnimalCLEFRecordImagePreprocessor(
        dataset_name=str(dataset_name),
        canonicalize_orientation=bool(canonicalize_orientation),
        preserve_aspect_ratio=bool(preserve_aspect_ratio),
    )


def build_transform(
    input_size: int,
    is_training: bool = False,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
    grayscale_prob: float = 0.0,
    blur_prob: float = 0.0,
    blur_kernel_size: int = 5,
    downsample_prob: float = 0.0,
    downsample_min_scale: float = 0.5,
    jpeg_prob: float = 0.0,
    jpeg_quality_min: int = 35,
    jpeg_quality_max: int = 85,
    preserve_aspect_ratio: bool = False,
    hflip_prob: float = 0.5,
    random_erasing_prob: float = 0.5,
    random_rotation_degrees: float = 15.0,
    train_crop_scale_min: float = 0.9,
    train_crop_scale_max: float = 1.0,
    color_jitter_brightness: float = 0.2,
    color_jitter_contrast: float = 0.2,
    color_jitter_saturation: float = 0.2,
    color_jitter_hue: float = 0.1,
) -> T.Compose:
    mean = mean or (0.485, 0.456, 0.406)
    std = std or (0.229, 0.224, 0.225)
    if is_training:
        train_steps: List[Any] = []
        crop_scale_min = float(min(train_crop_scale_min, train_crop_scale_max))
        crop_scale_max = float(max(train_crop_scale_min, train_crop_scale_max))
        if bool(preserve_aspect_ratio):
            train_steps.append(ResizePadToSquare(input_size))
            if float(hflip_prob) > 0.0:
                train_steps.append(T.RandomHorizontalFlip(p=float(hflip_prob)))
            if float(random_rotation_degrees) > 0.0:
                train_steps.append(T.RandomRotation(float(random_rotation_degrees)))
        else:
            train_steps.append(T.RandomResizedCrop(input_size, scale=(crop_scale_min, crop_scale_max)))
            if float(hflip_prob) > 0.0:
                train_steps.append(T.RandomHorizontalFlip(p=float(hflip_prob)))
            if float(random_rotation_degrees) > 0.0:
                train_steps.append(T.RandomRotation(float(random_rotation_degrees)))
        if float(grayscale_prob) > 0.0:
            train_steps.append(T.RandomGrayscale(p=float(grayscale_prob)))
        if float(blur_prob) > 0.0:
            kernel_size = int(max(3, blur_kernel_size))
            if kernel_size % 2 == 0:
                kernel_size += 1
            train_steps.append(T.RandomApply([T.GaussianBlur(kernel_size=kernel_size, sigma=(0.1, 2.0))], p=float(blur_prob)))
        if float(downsample_prob) > 0.0:
            train_steps.append(RandomDownsampleUpsample(p=float(downsample_prob), min_scale=float(downsample_min_scale)))
        if float(jpeg_prob) > 0.0:
            train_steps.append(
                RandomJpegCompression(
                    p=float(jpeg_prob),
                    quality_min=int(jpeg_quality_min),
                    quality_max=int(jpeg_quality_max),
                )
            )
        train_steps.extend([
            T.ColorJitter(
                brightness=float(max(0.0, color_jitter_brightness)),
                contrast=float(max(0.0, color_jitter_contrast)),
                saturation=float(max(0.0, color_jitter_saturation)),
                hue=float(max(0.0, color_jitter_hue)),
            ),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
        if float(random_erasing_prob) > 0.0:
            train_steps.append(
                T.RandomErasing(
                    p=float(random_erasing_prob),
                    scale=(0.02, 0.20),
                    ratio=(0.3, 3.3),
                    value=0,
                )
            )
        return T.Compose(train_steps)
    return T.Compose([
        ResizePadToSquare(input_size) if bool(preserve_aspect_ratio) else T.Resize((input_size, input_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def _extract_backbone_module(encoder: nn.Module) -> Optional[nn.Module]:
    if isinstance(encoder, nn.Sequential) and len(encoder) > 0:
        return encoder[0]
    if hasattr(encoder, 'backbone'):
        module = getattr(encoder, 'backbone')
        if isinstance(module, nn.Module):
            return module
    if hasattr(encoder, 'hf'):
        return getattr(encoder, 'hf')
    return None


def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad = requires_grad


def _get_nested_module(root: nn.Module, path: str) -> Optional[nn.Module]:
    current: Any = root
    for part in str(path).split('.'):
        if current is None or not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current if isinstance(current, nn.Module) else None


def _resolve_last_stage_modules(backbone: nn.Module) -> Tuple[List[nn.Module], List[str]]:
    preferred_paths = [
        'vision_model.encoder.layers',
        'encoder.layer',
        'model.encoder.layers',
        'layers',
        'blocks',
        'stages',
        'layer4',
        'features',
    ]
    for path in preferred_paths:
        module = _get_nested_module(backbone, path)
        if module is None:
            continue
        if isinstance(module, (nn.Sequential, nn.ModuleList)) and len(module) > 0:
            return [module[-1]], [f'{path}[-1]']
        children = list(module.children())
        if children:
            return [children[-1]], [f'{path}.{len(children) - 1}']
        return [module], [path]
    children = list(backbone.named_children())
    if children:
        name, module = children[-1]
        return [module], [name]
    return [backbone], ['<backbone>']


def _split_encoder_trainable_groups(
    encoder: nn.Module,
    freeze_mode: str,
) -> Tuple[List[nn.Parameter], List[nn.Parameter], int, int, List[str]]:
    mode = str(freeze_mode or 'head_only').strip().lower()
    backbone = _extract_backbone_module(encoder)
    encoder_params = list(encoder.parameters())
    backbone_params = list(backbone.parameters()) if backbone is not None else []
    backbone_param_ids = {id(p) for p in backbone_params}
    original_non_backbone = [p for p in encoder_params if id(p) not in backbone_param_ids]
    trainable_head: List[nn.Parameter] = []
    trainable_backbone: List[nn.Parameter] = []
    selected_module_names: List[str] = []

    for p in encoder_params:
        p.requires_grad = False

    if mode == 'full_encoder':
        for p in encoder_params:
            p.requires_grad = True
        trainable_head = list(original_non_backbone)
        trainable_backbone = list(backbone_params)
        selected_module_names = ['<full_encoder>']
    elif mode == 'last_stage' and backbone is not None:
        for p in original_non_backbone:
            p.requires_grad = True
            trainable_head.append(p)
        last_stage_modules, selected_module_names = _resolve_last_stage_modules(backbone)
        seen_ids = set()
        for module in last_stage_modules:
            for p in module.parameters():
                if id(p) in seen_ids:
                    continue
                p.requires_grad = True
                trainable_backbone.append(p)
                seen_ids.add(id(p))
    else:
        for p in original_non_backbone:
            p.requires_grad = True
            trainable_head.append(p)

    return (
        trainable_head,
        trainable_backbone,
        int(sum(p.numel() for p in trainable_head)),
        int(sum(p.numel() for p in trainable_backbone)),
        selected_module_names,
    )


def _ensure_lazy_projection(encoder: nn.Module, input_size: int, device: str) -> None:
    """Run a dummy forward to trigger any lazily-created projection layers.

    Many HF or custom encoders create a projection (`proj`) on first forward.
    Call this with a zero tensor matching the expected image shape so the
    projection weight tensors are instantiated and will appear in
    `state_dict()`.
    """
    # keep the original training/eval mode
    was_training = encoder.training
    encoder.to(device)
    encoder.eval()
    try:
        with torch.no_grad():
            # Typical image input: (B, C, H, W)
            dummy = torch.zeros(1, 3, input_size, input_size, device=device)
            _ = encoder(dummy)
    except Exception as exc:
        # Best-effort: print a warning but do not raise; lazy projection may
        # still be created on subsequent real forward passes.
        print(f"_ensure_lazy_projection: dummy forward failed: {exc}")
    finally:
        if was_training:
            encoder.train()


def get_encoder_config_for_name(name: str, backbone_variant: str = 'auto') -> Tuple[int, Dict[str, Any]]:
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    variant = str(backbone_variant or 'auto').strip().lower()
    if name in ['SalamanderID2025', 'SeaTurtleID2022']:
        if variant in {'efficientnetv2_rw_s', 'efficientnetv2-s', 'effnetv2_rw_s'}:
            preprocess = {'mean': imagenet_mean, 'std': imagenet_std, 'input_size': 384}
            try:
                backbone = timm.create_model('efficientnetv2_rw_s.ra2_in1k', pretrained=True, num_classes=0, global_pool='avg')
                cfg = resolve_data_config({}, model=backbone)
                input_size = cfg.get('input_size', (3, 384, 384))
                preprocess['input_size'] = int(max(input_size[1:])) if len(input_size) >= 3 else 384
                preprocess['mean'] = tuple(float(x) for x in cfg.get('mean', imagenet_mean))
                preprocess['std'] = tuple(float(x) for x in cfg.get('std', imagenet_std))
            except Exception:
                pass
            return int(preprocess['input_size']), preprocess
        preprocess = {'mean': imagenet_mean, 'std': imagenet_std, 'input_size': 384}
        return 384, preprocess
    if name in ['LynxID2025', 'TexasHornedLizards']:
        preprocess = {'mean': imagenet_mean, 'std': imagenet_std, 'input_size': 512}
        try:
            processor = AutoImageProcessor.from_pretrained('conservationxlabs/miewid-msv3', trust_remote_code=True)
            if hasattr(processor, 'image_mean') and hasattr(processor, 'image_std'):
                preprocess['mean'] = tuple(float(x) for x in processor.image_mean)
                preprocess['std'] = tuple(float(x) for x in processor.image_std)
            size = getattr(processor, 'size', None)
            if isinstance(size, dict):
                if 'height' in size and 'width' in size:
                    preprocess['input_size'] = int(max(size['height'], size['width']))
                elif 'shortest_edge' in size:
                    preprocess['input_size'] = int(size['shortest_edge'])
            elif isinstance(size, (list, tuple)) and len(size) >= 1:
                preprocess['input_size'] = int(size[0])
        except Exception:
            pass
        return int(preprocess['input_size']), preprocess
    preprocess = {'mean': imagenet_mean, 'std': imagenet_std, 'input_size': 224}
    return 224, preprocess

def create_encoder_for_name(
    name: str,
    embedding_dim: int = 256,
    device: str = 'cpu',
    gem_p: float = 1.0,
    backbone_variant: str = 'auto',
    use_salamander_multibranch: bool = False,
    use_salamander_aux_attention: bool = False,
    salamander_aux_attention_weight: float = 0.35,
    salamander_stripe_parts: Optional[Sequence[int]] = None,
):
    variant = str(backbone_variant or 'auto').strip().lower()
    encoder_input_size, preprocess = get_encoder_config_for_name(name, backbone_variant=variant)
    if name in ['SalamanderID2025', 'SeaTurtleID2022']:
        backbone_name = 'hf-hub:BVRA/MegaDescriptor-L-384'
        if variant in {'efficientnetv2_rw_s', 'efficientnetv2-s', 'effnetv2_rw_s'}:
            backbone_name = 'efficientnetv2_rw_s.ra2_in1k'
        if name == 'SalamanderID2025' and bool(use_salamander_multibranch):
            class SalamanderTimmEncoder(nn.Module):
                def __init__(
                    self,
                    backbone_name: str,
                    embedding_dim: int,
                    preprocess_cfg: Mapping[str, Any],
                    gem_power: float,
                    stripe_parts: Optional[Sequence[int]],
                    aux_attention: bool,
                    aux_attention_weight: float,
                ):
                    super().__init__()
                    self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool='')
                    self._embedding_dim = int(embedding_dim)
                    self.proj = None
                    self.p = nn.Parameter(torch.ones(1) * max(1.0, float(gem_power)))
                    self.parts = tuple(sorted(set(int(x) for x in (stripe_parts or (2, 3, 4)) if int(x) >= 2))) or (2, 3, 4)
                    self.use_aux_attention = bool(aux_attention)
                    self.aux_attention_weight = float(max(0.0, aux_attention_weight))
                    mean = tuple(float(x) for x in preprocess_cfg.get('mean', (0.485, 0.456, 0.406)))
                    std = tuple(float(x) for x in preprocess_cfg.get('std', (0.229, 0.224, 0.225)))
                    self.register_buffer('_norm_mean', torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
                    self.register_buffer('_norm_std', torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

                def _gem_pool(self, feat_map: torch.Tensor) -> torch.Tensor:
                    pooled = F.avg_pool2d(
                        feat_map.clamp(min=1e-6).pow(self.p),
                        (feat_map.size(-2), feat_map.size(-1)),
                    ).pow(1.0 / self.p)
                    return pooled.flatten(1)

                def _compute_attention(self, x: torch.Tensor, feat_map: torch.Tensor) -> torch.Tensor:
                    rgb = torch.clamp(x * self._norm_std + self._norm_mean, 0.0, 1.0)
                    r = rgb[:, 0:1]
                    g = rgb[:, 1:2]
                    b = rgb[:, 2:3]
                    luminance = 0.299 * r + 0.587 * g + 0.114 * b
                    saturation = rgb.max(dim=1, keepdim=True).values - rgb.min(dim=1, keepdim=True).values
                    yellow = torch.clamp(torch.minimum(r, g) - 0.75 * b, min=0.0)
                    dark = torch.clamp(0.55 - luminance, min=0.0) / 0.55
                    attention = 0.50 * yellow + 0.30 * dark + 0.20 * saturation
                    attention = F.avg_pool2d(attention, kernel_size=5, stride=1, padding=2)
                    attention = attention / attention.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
                    return F.interpolate(attention, size=feat_map.shape[-2:], mode='bilinear', align_corners=False).clamp(0.0, 1.0)

                def _pool_stripes(self, feat_map: torch.Tensor) -> List[torch.Tensor]:
                    stripes: List[torch.Tensor] = []
                    for part_count in self.parts:
                        for chunk in torch.chunk(feat_map, int(part_count), dim=2):
                            if chunk.numel() == 0:
                                continue
                            stripes.append(self._gem_pool(chunk))
                    return stripes

                def _forward_feature_map(self, x: torch.Tensor) -> Optional[torch.Tensor]:
                    if hasattr(self.backbone, 'forward_features'):
                        feat_map = self.backbone.forward_features(x)
                        if isinstance(feat_map, torch.Tensor) and feat_map.ndim == 4:
                            return feat_map
                    return None

                def _fallback_forward(self, x: torch.Tensor) -> torch.Tensor:
                    out = self.backbone(x)
                    if isinstance(out, torch.Tensor):
                        if out.ndim == 4:
                            return self._gem_pool(out)
                        if out.ndim == 2:
                            return out
                    raise RuntimeError('SalamanderTimmEncoder received an unsupported backbone output')

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    feat_map = self._forward_feature_map(x)
                    if feat_map is None:
                        fused = self._fallback_forward(x)
                    else:
                        branch_feats: List[torch.Tensor] = [self._gem_pool(feat_map)]
                        if self.use_aux_attention:
                            attention = self._compute_attention(x, feat_map)
                            attended = feat_map * (1.0 + self.aux_attention_weight * attention)
                            branch_feats.append(self._gem_pool(attended))
                            branch_feats.extend(self._pool_stripes(attended))
                        else:
                            branch_feats.extend(self._pool_stripes(feat_map))
                        fused = torch.cat(branch_feats, dim=1)
                    if self.proj is None:
                        self.proj = nn.Linear(int(fused.shape[1]), self._embedding_dim).to(fused.device)
                    return self.proj(fused)

            encoder = SalamanderTimmEncoder(
                backbone_name=backbone_name,
                embedding_dim=embedding_dim,
                preprocess_cfg=preprocess,
                gem_power=gem_p,
                stripe_parts=salamander_stripe_parts,
                aux_attention=bool(use_salamander_aux_attention),
                aux_attention_weight=float(salamander_aux_attention_weight),
            )
            return encoder.to(device), encoder_input_size, preprocess
        backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool='avg')
        backbone_out = backbone.num_features
        encoder = nn.Sequential(
            backbone,
            nn.Linear(backbone_out, embedding_dim),
        )
        return encoder.to(device), encoder_input_size, preprocess
    elif name in ['LynxID2025', 'TexasHornedLizards']:
        hf_model = AutoModel.from_pretrained('conservationxlabs/miewid-msv3', trust_remote_code=True)
        class HFEncoder(nn.Module):
            def __init__(self, hf_model, embedding_dim, p=3.0):
                super().__init__()
                self.hf = hf_model
                self._embedding_dim = embedding_dim
                self.proj = None
                self.p = nn.Parameter(torch.ones(1) * p) # GeM power

            def forward(self, x):
                outputs = self.hf(x)
                if isinstance(outputs, torch.Tensor):
                    out = outputs
                elif hasattr(outputs, 'pooler_output') and getattr(outputs, 'pooler_output') is not None:
                    out = outputs.pooler_output
                elif hasattr(outputs, 'last_hidden_state') and getattr(outputs, 'last_hidden_state') is not None:
                    out = outputs.last_hidden_state
                elif isinstance(outputs, (list, tuple)) and len(outputs) > 0:
                    out = outputs[0]
                else:
                    raise RuntimeError('HF model returned an unexpected output structure')

                if out.dim() == 3:
                    # Transformer-style output: [B, seq_len, hidden]
                    out = out[:, 0]
                elif out.dim() > 3:
                    pool_dims = tuple(range(2, out.dim()))
                    if self.p.item() > 1.0:
                        out = (out.clamp(min=1e-6).pow(self.p).mean(dim=pool_dims)).pow(1.0 / self.p)
                    else:
                        out = out.mean(dim=pool_dims)

                feat_dim = out.shape[1]
                if self.proj is None:
                    self.proj = nn.Linear(feat_dim, self._embedding_dim).to(out.device)
                out = self.proj(out)
                return out

        encoder = HFEncoder(hf_model, embedding_dim, p=gem_p)
        if variant in {
            'miewid_msv3_multibranch',
            'miewid-msv3-multibranch',
            'miewid_multibranch',
            'miewid_msv3_partaware',
            'miewid-msv3-partaware',
            'miewid_partaware',
            'miewid_msv3_flankpatch',
            'miewid-msv3-flankpatch',
            'miewid_flankpatch',
        }:
            class HFMultiBranchEncoder(nn.Module):
                def __init__(
                    self,
                    hf_model,
                    embedding_dim,
                    preprocess_cfg,
                    p=3.0,
                    use_part_attention=False,
                    use_patch_branch=False,
                ):
                    super().__init__()
                    self.hf = hf_model
                    self._embedding_dim = embedding_dim
                    self.proj = None
                    self.p = nn.Parameter(torch.ones(1) * p)
                    self.parts = (2, 3)
                    self.use_part_attention = bool(use_part_attention)
                    self.use_patch_branch = bool(use_patch_branch)
                    self._last_aux_outputs: Dict[str, torch.Tensor] = {}
                    mean = tuple(float(x) for x in preprocess_cfg.get('mean', (0.485, 0.456, 0.406)))
                    std = tuple(float(x) for x in preprocess_cfg.get('std', (0.229, 0.224, 0.225)))
                    self.register_buffer('_norm_mean', torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
                    self.register_buffer('_norm_std', torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

                def _gem_pool(self, feat_map: torch.Tensor) -> torch.Tensor:
                    pooled = F.avg_pool2d(
                        feat_map.clamp(min=1e-6).pow(self.p),
                        (feat_map.size(-2), feat_map.size(-1)),
                    ).pow(1.0 / self.p)
                    return pooled.flatten(1)

                def _pool_global(self, feat_map: torch.Tensor) -> torch.Tensor:
                    global_feat = self._gem_pool(feat_map)
                    bn = getattr(self.hf, 'bn', None)
                    if isinstance(bn, nn.BatchNorm1d) and int(getattr(bn, 'num_features', -1)) == int(global_feat.shape[1]):
                        global_feat = bn(global_feat)
                    return global_feat

                def _pool_stripes(self, feat_map: torch.Tensor, parts: int) -> List[torch.Tensor]:
                    stripes = []
                    for chunk in torch.chunk(feat_map, int(parts), dim=2):
                        if chunk.numel() == 0:
                            continue
                        stripes.append(self._gem_pool(chunk))
                    return stripes

                def _recover_rgb(self, x: torch.Tensor) -> torch.Tensor:
                    return torch.clamp(x * self._norm_std + self._norm_mean, 0.0, 1.0)

                def _foreground_mask(self, x: torch.Tensor) -> torch.Tensor:
                    rgb = self._recover_rgb(x)
                    luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
                    max_rgb = rgb.amax(dim=1, keepdim=True)
                    fg = torch.where((max_rgb > 0.06) | (luma > 0.04), 1.0, 0.0).to(rgb.dtype)
                    return F.avg_pool2d(fg, kernel_size=9, stride=1, padding=4).clamp(0.0, 1.0)

                def _compute_part_attention(self, x: torch.Tensor, feat_map: torch.Tensor) -> torch.Tensor:
                    rgb = self._recover_rgb(x)
                    luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
                    fg = self._foreground_mask(x)
                    local_mean = F.avg_pool2d(rgb, kernel_size=7, stride=1, padding=3)
                    texture = (rgb - local_mean).abs().mean(dim=1, keepdim=True)
                    texture = texture / texture.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
                    yy = torch.linspace(-1.0, 1.0, rgb.shape[-2], device=rgb.device, dtype=rgb.dtype).view(1, 1, -1, 1)
                    xx = torch.linspace(-1.0, 1.0, rgb.shape[-1], device=rgb.device, dtype=rgb.dtype).view(1, 1, 1, -1)
                    center_prior = torch.exp(-((xx / 0.95) ** 2 + (yy / 0.70) ** 2))
                    edge_strength = (fg - F.avg_pool2d(fg, kernel_size=5, stride=1, padding=2)).abs().clamp(0.0, 1.0)
                    interior = fg * center_prior
                    attention = 0.55 * interior + 0.30 * (texture * fg) + 0.15 * fg
                    attention = attention * (1.0 - 0.35 * edge_strength)
                    attention = F.avg_pool2d(attention, kernel_size=5, stride=1, padding=2)
                    attention = attention / attention.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
                    return F.interpolate(attention, size=feat_map.shape[-2:], mode='bilinear', align_corners=False).clamp(0.0, 1.0)

                def _extract_flank_patch(self, x: torch.Tensor) -> torch.Tensor:
                    if x.ndim != 4 or x.shape[0] <= 0:
                        return x
                    fg = self._foreground_mask(x)
                    patches: List[torch.Tensor] = []
                    target_h = int(x.shape[-2])
                    target_w = int(x.shape[-1])
                    for idx in range(int(x.shape[0])):
                        mask = fg[idx, 0] > 0.08
                        coords = torch.nonzero(mask, as_tuple=False)
                        if coords.numel() <= 0:
                            patches.append(x[idx:idx + 1])
                            continue
                        y0 = int(coords[:, 0].min().item())
                        y1 = int(coords[:, 0].max().item()) + 1
                        x0 = int(coords[:, 1].min().item())
                        x1 = int(coords[:, 1].max().item()) + 1
                        box_h = max(1, y1 - y0)
                        box_w = max(1, x1 - x0)
                        inner_y0 = y0 + int(round(0.18 * box_h))
                        inner_y1 = y0 + int(round(0.82 * box_h))
                        inner_x0 = x0 + int(round(0.14 * box_w))
                        inner_x1 = x0 + int(round(0.86 * box_w))
                        if inner_y1 - inner_y0 < max(24, box_h // 3):
                            inner_y0 = y0 + int(round(0.10 * box_h))
                            inner_y1 = y0 + int(round(0.90 * box_h))
                        if inner_x1 - inner_x0 < max(24, box_w // 3):
                            inner_x0 = x0 + int(round(0.08 * box_w))
                            inner_x1 = x0 + int(round(0.92 * box_w))
                        inner_y0 = max(0, min(inner_y0, target_h - 2))
                        inner_y1 = max(inner_y0 + 1, min(inner_y1, target_h))
                        inner_x0 = max(0, min(inner_x0, target_w - 2))
                        inner_x1 = max(inner_x0 + 1, min(inner_x1, target_w))
                        crop = x[idx:idx + 1, :, inner_y0:inner_y1, inner_x0:inner_x1]
                        crop_mask = fg[idx:idx + 1, :, inner_y0:inner_y1, inner_x0:inner_x1]
                        crop = crop * (0.35 + 0.65 * crop_mask)
                        patches.append(F.interpolate(crop, size=(target_h, target_w), mode='bilinear', align_corners=False))
                    return torch.cat(patches, dim=0)

                def _fallback_forward(self, x: torch.Tensor) -> torch.Tensor:
                    outputs = self.hf(x)
                    if isinstance(outputs, torch.Tensor):
                        out = outputs
                    elif hasattr(outputs, 'pooler_output') and getattr(outputs, 'pooler_output') is not None:
                        out = outputs.pooler_output
                    elif hasattr(outputs, 'last_hidden_state') and getattr(outputs, 'last_hidden_state') is not None:
                        out = outputs.last_hidden_state
                    elif isinstance(outputs, (list, tuple)) and len(outputs) > 0:
                        out = outputs[0]
                    else:
                        raise RuntimeError('HF model returned an unexpected output structure')
                    if out.dim() == 3:
                        out = out[:, 0]
                    elif out.dim() > 3:
                        out = out.mean(dim=tuple(range(2, out.dim())))
                    return out

                def get_last_aux_outputs(self) -> Dict[str, torch.Tensor]:
                    return {str(k): v for k, v in self._last_aux_outputs.items()}

                def forward(self, x):
                    self._last_aux_outputs = {}
                    feat_map = None
                    backbone = getattr(self.hf, 'backbone', None)
                    if backbone is not None and hasattr(backbone, 'forward_features'):
                        feat_map = backbone.forward_features(x)
                    if not isinstance(feat_map, torch.Tensor) or feat_map.dim() != 4:
                        fused = self._fallback_forward(x)
                    else:
                        full_global = self._pool_global(feat_map)
                        branch_feats = [full_global]
                        self._last_aux_outputs['full_branch'] = full_global
                        stripe_source = feat_map
                        if self.use_part_attention:
                            attention = self._compute_part_attention(x, feat_map)
                            attended = feat_map * (1.0 + 0.60 * attention)
                            branch_feats.append(self._pool_global(attended))
                            stripe_source = attended
                        for part_count in self.parts:
                            branch_feats.extend(self._pool_stripes(stripe_source, part_count))
                        if self.use_patch_branch and backbone is not None and hasattr(backbone, 'forward_features'):
                            patch_x = self._extract_flank_patch(x)
                            patch_feat_map = backbone.forward_features(patch_x)
                            if isinstance(patch_feat_map, torch.Tensor) and patch_feat_map.dim() == 4:
                                patch_global = self._pool_global(patch_feat_map)
                                self._last_aux_outputs['patch_branch'] = patch_global
                                branch_feats.append(patch_global)
                                for part_count in self.parts:
                                    branch_feats.extend(self._pool_stripes(patch_feat_map, part_count))
                        fused = torch.cat(branch_feats, dim=1)
                    feat_dim = fused.shape[1]
                    if self.proj is None:
                        self.proj = nn.Linear(feat_dim, self._embedding_dim).to(fused.device)
                    return self.proj(fused)

            encoder = HFMultiBranchEncoder(
                hf_model,
                embedding_dim,
                preprocess_cfg=preprocess,
                p=gem_p,
                use_part_attention=variant in {'miewid_msv3_partaware', 'miewid-msv3-partaware', 'miewid_partaware'},
                use_patch_branch=variant in {'miewid_msv3_flankpatch', 'miewid-msv3-flankpatch', 'miewid_flankpatch'},
            )
        return encoder.to(device), encoder_input_size, preprocess
    backbone = timm.create_model('resnet50', pretrained=True, num_classes=0, global_pool='avg')
    backbone_out = backbone.num_features
    encoder = nn.Sequential(
        backbone,
        nn.Linear(backbone_out, embedding_dim),
    )
    return encoder.to(device), encoder_input_size, preprocess


def run_dbscan(similarity: np.ndarray, eps: float) -> np.ndarray:
    # Compatibility shim: in v2, discovery uses constrained hierarchical clustering.
    sim_threshold = 1.0 - float(eps)
    return run_constrained_hclust(similarity, threshold=sim_threshold)


def relabel_negatives(labels: Sequence[int]) -> np.ndarray:
    return np.array(labels, dtype=int)


def split_train_val(ds, open_frac: float, seed: int = 42, val_known_k: int = 2):
    """Split into train/val_known/val_unknown for lookup+discovery.

    - val_unknown: open-set IDs (all images of selected IDs)
    - val_known: one image per closed-set ID (only for IDs with >=2 samples)
    - train: remaining closed-set images + all singleton IDs
    """
    ids = ds.metadata['identity'].fillna('').astype(str)
    uniques = ids.unique()
    if len(uniques) <= 1:
        return ds, None, None

    rng = random.Random(seed)
    n_open = max(1, int(len(uniques) * open_frac))
    if n_open >= len(uniques):
        n_open = len(uniques) - 1
    open_ids = set(rng.sample(list(uniques), n_open))

    mask_open = ids.isin(open_ids)
    val_unknown_ds = ds.get_subset(mask_open)

    closed_indices = np.where(~mask_open)[0]
    train_indices = []
    val_known_indices = []

    closed_df = ds.metadata.iloc[closed_indices]
    for _, group in closed_df.groupby('identity'):
        indices = group.index.tolist()
        if len(indices) >= max(2, int(val_known_k)):
            val_count = max(2, int(val_known_k))
            val_pick = rng.sample(indices, val_count)
            val_known_indices.extend(val_pick)
            train_indices.extend([i for i in indices if i not in val_pick])
        else:
            train_indices.extend(indices)

    train_ds = ds.get_subset(train_indices)
    val_known_ds = ds.get_subset(val_known_indices)

    if len(train_ds) == 0:
        return ds, None, None
    return train_ds, val_known_ds, val_unknown_ds


def extract_embeddings(encoder: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    encoder.eval()
    feats = []
    with torch.inference_mode():
        for imgs, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            emb = encoder(imgs)
            emb = F.normalize(emb, dim=1).cpu().numpy()
            feats.append(emb)
    if not feats:
        return np.zeros((0, 0))
    return np.vstack(feats)


def extract_embeddings_and_labels(
    encoder: nn.Module,
    loader: Optional[DataLoader],
    device: str,
) -> Optional[Dict[str, Any]]:
    if loader is None:
        return None
    encoder.eval()
    feats: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    with torch.inference_mode():
        for imgs, batch_labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            emb = encoder(imgs)
            emb = F.normalize(emb, dim=1).cpu().numpy()
            feats.append(emb)
            labels.append(np.asarray(batch_labels.cpu().numpy(), dtype=int))
    if not feats:
        return None
    return {
        'features': np.vstack(feats).astype(np.float32),
        'labels': np.concatenate(labels, axis=0).astype(int),
        'records': _records_from_loader_dataset(loader.dataset),
    }


def _make_eval_loader_from_torch_dataset(torch_ds: Optional[Dataset], args) -> Optional[DataLoader]:
    if torch_ds is None:
        return None
    seed = getattr(args, 'seed', None)
    return DataLoader(
        torch_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        worker_init_fn=_seed_worker if seed is not None else None,
        generator=(torch.Generator().manual_seed(int(seed)) if seed is not None else None),
        **_loader_runtime_kwargs(
            num_workers=args.num_workers,
            pin_memory=bool(args.pin_memory),
            persistent_workers=bool(args.persistent_workers),
            prefetch_factor=int(args.prefetch_factor),
        ),
    )


def _extract_eval_caches(
    encoder: nn.Module,
    val_all_loader: Optional[DataLoader],
    val_known_loader: Optional[DataLoader],
    device: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    val_all_cache = extract_embeddings_and_labels(encoder, val_all_loader, device)
    val_known_cache = extract_embeddings_and_labels(encoder, val_known_loader, device)
    return val_all_cache, val_known_cache


def query_expansion(features: np.ndarray, k: int = 5, alpha: float = 0.5) -> np.ndarray:
    feats = np.asarray(features, dtype=np.float32)
    n = feats.shape[0]
    if n <= 1 or k <= 0:
        return feats
    
    topk = min(k, n - 1)
    # 利用矩阵乘法算相似度
    sim_matrix = np.dot(feats, feats.T)
    # 把自己与自己的相似度置为极小，防止把自己作为邻居
    np.fill_diagonal(sim_matrix, -np.inf)
    
    # 极速找 Top-K (argpartition比argsort快得多)
    topk_idx = np.argpartition(sim_matrix, -topk, axis=1)[:, -topk:]
    
    # 取出所有邻居的特征并求均值 (高级索引广播)
    # feats[topk_idx] 的形状是 (n, topk, dim)
    neighbor_mean = feats[topk_idx].mean(axis=1)
    
    expanded = feats + float(alpha) * neighbor_mean
    return expanded / (np.linalg.norm(expanded, axis=1, keepdims=True) + 1e-12)


def batch_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    labels = labels.long()
    valid = labels >= 0
    if int(valid.sum()) <= 1:
        return embeddings.sum() * 0.0
    feats = F.normalize(embeddings[valid], dim=1)
    labels = labels[valid]
    dist = 1.0 - torch.matmul(feats, feats.t())
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(dist.shape[0], device=dist.device, dtype=torch.bool)
    pos_mask = same & ~eye
    neg_mask = ~same
    if not torch.any(pos_mask) or not torch.any(neg_mask):
        return embeddings.sum() * 0.0
    sentinel = torch.finfo(dist.dtype).max / 4.0
    hardest_pos = torch.where(pos_mask, dist, torch.full_like(dist, -sentinel)).max(dim=1).values
    hardest_neg = torch.where(neg_mask, dist, torch.full_like(dist, sentinel)).min(dim=1).values
    valid_rows = (hardest_pos > -sentinel / 2.0) & (hardest_neg < sentinel / 2.0)
    if not torch.any(valid_rows):
        return embeddings.sum() * 0.0
    return F.relu(hardest_pos[valid_rows] - hardest_neg[valid_rows] + float(margin)).mean()


def k_reciprocal_rerank_similarity(
    similarity: np.ndarray,
    k1: int = 20,
    k2: int = 6,
    lambda_value: float = 0.3,
) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n <= 1 or k1 <= 0:
        return sim
    original_dist = np.maximum(0.0, 1.0 - np.clip(sim, -1.0, 1.0)).astype(np.float32)
    initial_rank = np.argsort(original_dist, axis=1)
    k1 = int(min(max(1, k1), n - 1))
    k2 = int(min(max(1, k2), n))
    V = np.zeros_like(original_dist, dtype=np.float32)

    for i in range(n):
        forward = initial_rank[i, :k1 + 1]
        backward = initial_rank[forward, :k1 + 1]
        reciprocal = forward[np.any(backward == i, axis=1)]
        expanded = reciprocal.copy()
        half_k = max(1, int(np.around(k1 / 2)))
        for candidate in reciprocal.tolist():
            candidate_forward = initial_rank[candidate, :half_k + 1]
            candidate_backward = initial_rank[candidate_forward, :half_k + 1]
            candidate_reciprocal = candidate_forward[np.any(candidate_backward == candidate, axis=1)]
            if candidate_reciprocal.size == 0:
                continue
            overlap = np.intersect1d(candidate_reciprocal, reciprocal)
            if overlap.size >= int(np.ceil(2.0 * candidate_reciprocal.size / 3.0)):
                expanded = np.append(expanded, candidate_reciprocal)
        expanded = np.unique(expanded)
        weights = np.exp(-original_dist[i, expanded])
        weight_sum = float(np.sum(weights))
        if weight_sum > 0.0:
            V[i, expanded] = weights / weight_sum

    if k2 > 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(n):
            V_qe[i] = np.mean(V[initial_rank[i, :k2]], axis=0)
        V = V_qe

    inv_index = [np.where(V[:, i] > 0)[0] for i in range(n)]
    jaccard_dist = np.ones_like(original_dist, dtype=np.float32)
    for i in range(n):
        non_zero = np.where(V[i] > 0)[0]
        if non_zero.size == 0:
            continue
        related = np.unique(np.concatenate([inv_index[idx] for idx in non_zero]))
        V_i = V[i, non_zero]                # 形状: (M,)
        V_related = V[related][:, non_zero] # 形状: (R, M)
        
        # 广播计算，直接求出所有的 min_sum，无需内层 for 循环！
        min_sum = np.minimum(V_related, V_i).sum(axis=1)
        jaccard_dist[i, related] = 1.0 - min_sum / (2.0 - min_sum + 1e-12)

    final_dist = (1.0 - float(lambda_value)) * jaccard_dist + float(lambda_value) * original_dist
    final_sim = 1.0 - final_dist
    np.fill_diagonal(final_sim, 1.0)
    return np.clip(final_sim, -1.0, 1.0).astype(np.float32)


def _topk_neighbor_indices(similarity: np.ndarray, topk: int) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n == 0 or topk <= 0:
        return np.zeros((n, 0), dtype=int)
    topk = int(min(topk, max(0, n - 1)))
    order = np.argsort(sim, axis=1)
    out = []
    for i in range(n):
        row = [int(j) for j in order[i].tolist() if int(j) != i]
        out.append(row[-topk:] if topk > 0 else [])
    return np.asarray(out, dtype=int)


def _neighbor_consistency(before_similarity: np.ndarray, after_similarity: np.ndarray, topk: int = 10) -> float:
    before = _topk_neighbor_indices(before_similarity, topk=topk)
    after = _topk_neighbor_indices(after_similarity, topk=topk)
    if before.shape[0] == 0:
        return float('nan')
    overlaps: List[float] = []
    for b, a in zip(before, after):
        bs = set(int(x) for x in b.tolist())
        aset = set(int(x) for x in a.tolist())
        union = bs | aset
        if not union:
            overlaps.append(1.0)
        else:
            overlaps.append(float(len(bs & aset) / max(1, len(union))))
    return float(np.mean(overlaps)) if overlaps else float('nan')


def _estimate_gmm_similarity_center(similarity: np.ndarray, topk: int = 20) -> Optional[float]:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if sim.size == 0 or n <= 1:
        return None
    topk = int(min(max(1, topk), n - 1))
    order = np.argsort(sim, axis=1)[:, -(topk + 1):]
    collected: List[np.ndarray] = []
    for i in range(n):
        nbrs = [int(j) for j in order[i].tolist() if int(j) != i]
        if nbrs:
            collected.append(np.clip(sim[i, nbrs[-topk:]], -1.0, 1.0))
    if not collected:
        return None
    values = np.concatenate(collected, axis=0).reshape(-1, 1)
    if values.shape[0] < 32:
        return None
    if values.shape[0] > 50000:
        choice = np.linspace(0, values.shape[0] - 1, num=50000, dtype=int)
        values = values[choice]
    try:
        from sklearn.mixture import GaussianMixture  # lazy import: training should still run without sklearn
        gmm = GaussianMixture(n_components=2, covariance_type='full', random_state=42)
        gmm.fit(values)
        means = np.sort(gmm.means_.reshape(-1).astype(np.float32))
        if means.shape[0] == 2:
            return float(np.clip((means[0] + means[1]) * 0.5, 0.0, 1.0))
    except Exception:
        pass
    q_low = float(np.quantile(values, 0.35))
    q_high = float(np.quantile(values, 0.85))
    return float(np.clip(0.5 * (q_low + q_high), 0.0, 1.0))


def _derive_test_time_eps_candidates(similarity_center: Optional[float], fallback_eps: float) -> List[float]:
    if similarity_center is None:
        center_eps = float(fallback_eps)
    else:
        center_eps = float(np.clip(1.0 - float(similarity_center), 0.05, 0.95))
    offsets = [-0.06, -0.03, 0.0, 0.03, 0.06]
    candidates = [float(np.clip(center_eps + off, 0.05, 0.95)) for off in offsets]
    return sorted(set(round(v, 4) for v in candidates))


def _candidate_alpha_ss_values(base_alpha: float) -> List[float]:
    vals = [
        max(0.0, float(base_alpha) - 0.15),
        float(base_alpha),
        min(0.5, float(base_alpha) + 0.15),
    ]
    return sorted(set(round(v, 4) for v in vals))


def _candidate_alpha_ss_values_for_dataset(dataset_name: str, base_alpha: float) -> List[float]:
    if str(dataset_name) == 'SeaTurtleID2022':
        return [0.0, 0.10, 0.15]
    if str(dataset_name) == 'LynxID2025':
        return [0.05]
    return _candidate_alpha_ss_values(base_alpha)


def _candidate_alpha_id_values_for_dataset(dataset_name: str, base_alpha_id: float) -> List[float]:
    if str(dataset_name) == 'TexasHornedLizards':
        return [0.0]
    if str(dataset_name) == 'LynxID2025':
        return [0.10]
    return sorted(set(round(v, 4) for v in [0.0, float(base_alpha_id)] if float(v) >= 0.0))


def _candidate_qe_k_values_for_dataset(dataset_name: str, raw_candidates: Sequence[int], fallback_k: int) -> List[int]:
    if str(dataset_name) == 'LynxID2025':
        return [2]
    vals = [int(x) for x in raw_candidates] if raw_candidates else [int(fallback_k)]
    return vals[:3]


def _candidate_eps_values_for_dataset(dataset_name: str, default_eps: List[float], fallback_eps: float) -> List[float]:
    if str(dataset_name) == 'LynxID2025':
        return [0.43]
    return default_eps


def _node_top2_margin(similarity: np.ndarray, exclude_self: bool = True) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    score = np.array(sim, copy=True)
    if exclude_self and score.shape[0] == score.shape[1]:
        np.fill_diagonal(score, -1e9)
    if score.shape[1] <= 1:
        return np.ones((n,), dtype=np.float32)
    order = np.argsort(score, axis=1)
    top1 = score[np.arange(n), order[:, -1]]
    top2 = score[np.arange(n), order[:, -2]]
    margin = np.clip(top1 - top2, 0.0, 1.0)
    return margin.astype(np.float32)


def _row_topk_mean(similarity: np.ndarray, topk: int) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    work = np.array(sim, copy=True)
    if work.shape[0] == work.shape[1]:
        np.fill_diagonal(work, -1e9)
    keep = min(max(1, int(topk)), max(1, work.shape[1]))
    order = np.argpartition(work, -keep, axis=1)[:, -keep:]
    values = np.take_along_axis(work, order, axis=1)
    values = np.where(values < -1e8, 0.0, values)
    return np.mean(values, axis=1).astype(np.float32)


def _reciprocal_support_matrix(similarity: np.ndarray, topk: int) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    support = np.zeros((n, n), dtype=np.float32)
    if n <= 1 or topk <= 0:
        return support
    pairs = _mutual_topk_pairs_np(sim, topk=int(topk))
    if not pairs:
        return support
    denom = float(max(1, int(topk)))
    for i, j in pairs:
        value = float(np.clip((sim[i, j] + 1.0) * 0.5, 0.0, 1.0))
        support[int(i), int(j)] = value / denom + 0.5
        support[int(j), int(i)] = value / denom + 0.5
    return np.clip(support, 0.0, 1.0)


def build_confidence_graph(
    pre_local_sim_all: np.ndarray,
    fused_sim_all: np.ndarray,
    n_proto: int,
    anchor_ids: np.ndarray,
    rerank_stats: Optional[Any],
    args,
    route_name: str,
) -> Dict[str, Any]:
    fused = np.asarray(fused_sim_all, dtype=np.float32)
    base = np.asarray(pre_local_sim_all, dtype=np.float32)
    n_total = int(fused.shape[0])
    n_samples = int(n_total - n_proto)
    sample_slice = slice(n_proto, n_total)
    sample_global = base[sample_slice, sample_slice] if n_samples > 0 else np.zeros((0, 0), dtype=np.float32)
    sample_fused = fused[sample_slice, sample_slice] if n_samples > 0 else np.zeros((0, 0), dtype=np.float32)
    local_ss = getattr(rerank_stats, 'sample_sample_local_scores', None)
    if local_ss is None or np.asarray(local_ss).shape != sample_fused.shape:
        local_ss = np.zeros_like(sample_fused, dtype=np.float32)
    local_ss = np.asarray(local_ss, dtype=np.float32)
    reciprocal_support = _reciprocal_support_matrix(sample_global, topk=int(getattr(args, 'graph_topk', 12)))
    global_margin = _node_top2_margin(sample_global, exclude_self=True) if n_samples > 0 else np.zeros((0,), dtype=np.float32)
    cluster_consistency = _row_topk_mean(sample_global, topk=min(int(getattr(args, 'graph_topk', 12)), max(1, n_samples - 1))) if n_samples > 0 else np.zeros((0,), dtype=np.float32)
    ss_confidence = np.zeros_like(sample_fused, dtype=np.float32)
    ss_weight = np.zeros_like(sample_fused, dtype=np.float32)
    ss_alpha = np.zeros_like(sample_fused, dtype=np.float32)
    if n_samples > 0:
        margin_pair = 0.5 * (global_margin[:, None] + global_margin[None, :])
        consistency_pair = 0.5 * (cluster_consistency[:, None] + cluster_consistency[None, :])
        local_strength = np.clip((local_ss + 1.0) * 0.5, 0.0, 1.0)
        global_strength = np.clip((sample_global + 1.0) * 0.5, 0.0, 1.0)
        ss_confidence = np.clip(
            0.30 * margin_pair
            + 0.25 * reciprocal_support
            + 0.25 * local_strength
            + 0.20 * consistency_pair,
            0.0,
            1.0,
        ).astype(np.float32)
        np.fill_diagonal(ss_confidence, 0.0)
        ss_alpha = np.clip(float(getattr(args, 'rerank_alpha_ss', 0.0)) * (0.35 + ss_confidence), 0.0, 1.0).astype(np.float32)
        ss_weight = ((1.0 - ss_alpha) * global_strength + ss_alpha * np.where(local_strength > 0.0, local_strength, global_strength)).astype(np.float32)
        np.fill_diagonal(ss_weight, 0.0)

    sp_confidence = np.zeros((n_samples, n_proto), dtype=np.float32)
    sp_weight = np.zeros((n_samples, n_proto), dtype=np.float32)
    sp_alpha = np.zeros((n_samples, n_proto), dtype=np.float32)
    if n_proto > 0 and n_samples > 0:
        sample_proto_global = base[sample_slice, :n_proto]
        local_sp = getattr(rerank_stats, 'sample_identity_local_scores', None)
        if local_sp is None or np.asarray(local_sp).shape != sample_proto_global.shape:
            local_sp = np.zeros_like(sample_proto_global, dtype=np.float32)
        local_sp = np.asarray(local_sp, dtype=np.float32)
        proto_margin = _node_top2_margin(sample_proto_global, exclude_self=False)
        proto_top = np.argmax(sample_proto_global, axis=1)
        receiver_counts = np.bincount(proto_top, minlength=n_proto).astype(np.float32)
        receiver_ratio = receiver_counts / max(1.0, float(np.sum(receiver_counts)))
        overload = receiver_ratio[np.newaxis, :]
        local_strength = np.clip((local_sp + 1.0) * 0.5, 0.0, 1.0)
        global_strength = np.clip((sample_proto_global + 1.0) * 0.5, 0.0, 1.0)
        proto_margin_pair = np.repeat(proto_margin[:, None], n_proto, axis=1)
        consistency_pair = np.repeat(cluster_consistency[:, None], n_proto, axis=1)
        sp_confidence = np.clip(
            0.45 * proto_margin_pair
            + 0.30 * local_strength
            + 0.25 * consistency_pair
            - 0.20 * np.maximum(0.0, overload - 0.25),
            0.0,
            1.0,
        ).astype(np.float32)
        base_alpha_id = float(getattr(args, 'rerank_alpha_id', 0.0)) if str(route_name) == 'hybrid' else 0.0
        sp_alpha = np.clip(base_alpha_id * (0.25 + sp_confidence) * (1.0 - np.maximum(0.0, overload - 0.20)), 0.0, 1.0).astype(np.float32)
        sp_weight = ((1.0 - sp_alpha) * global_strength + sp_alpha * np.where(local_strength > 0.0, local_strength, global_strength)).astype(np.float32)

    pp_weight = np.zeros((n_proto, n_proto), dtype=np.float32)
    if n_proto > 0:
        pp_weight = np.clip((base[:n_proto, :n_proto] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
        np.fill_diagonal(pp_weight, 0.0)

    return {
        'ss_weight': ss_weight,
        'ss_confidence': ss_confidence,
        'ss_alpha': ss_alpha,
        'sp_weight': sp_weight,
        'sp_confidence': sp_confidence,
        'sp_alpha': sp_alpha,
        'pp_weight': pp_weight,
        'route': str(route_name),
        'edge_type_counts': {
            'ss': int(np.sum(ss_confidence >= float(getattr(args, 'graph_min_confidence', 0.18)))),
            'sp': int(np.sum(sp_confidence >= float(getattr(args, 'graph_min_confidence', 0.18)))) if n_proto > 0 else 0,
            'pp': int(np.sum(pp_weight > 0.0)) if n_proto > 0 else 0,
        },
        'high_confidence_ratio': float(np.mean(ss_confidence >= 0.60)) if ss_confidence.size > 0 else 0.0,
        'proto_gated_off_ratio': float(np.mean(sp_alpha <= 0.0)) if sp_alpha.size > 0 else 1.0,
        'graph_min_confidence': float(getattr(args, 'graph_min_confidence', 0.18)),
        'graph_sample_threshold_offset': float(getattr(args, 'graph_sample_threshold_offset', 0.05)),
        'graph_proto_threshold_offset': float(getattr(args, 'graph_proto_threshold_offset', 0.02)),
    }


def cluster_confidence_graph(
    graph_payload: Mapping[str, Any],
    threshold: float,
    n_proto: int,
    anchor_ids: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    ss_weight = np.asarray(graph_payload.get('ss_weight', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32)
    ss_conf = np.asarray(graph_payload.get('ss_confidence', np.zeros_like(ss_weight)), dtype=np.float32)
    sp_weight = np.asarray(graph_payload.get('sp_weight', np.zeros((ss_weight.shape[0], n_proto), dtype=np.float32)), dtype=np.float32)
    sp_conf = np.asarray(graph_payload.get('sp_confidence', np.zeros_like(sp_weight)), dtype=np.float32)
    pp_weight = np.asarray(graph_payload.get('pp_weight', np.zeros((n_proto, n_proto), dtype=np.float32)), dtype=np.float32)
    n_samples = int(ss_weight.shape[0])
    n_total = int(n_proto + n_samples)
    min_conf = float(graph_payload.get('graph_min_confidence', 0.18))
    ss_thr = max(0.0, float(threshold) - float(graph_payload.get('graph_sample_threshold_offset', 0.05)))
    sp_thr = max(0.0, float(threshold) - float(graph_payload.get('graph_proto_threshold_offset', 0.02)))

    parent = np.arange(n_total, dtype=int)
    rank = np.zeros((n_total,), dtype=int)
    cluster_anchor = np.full((n_total,), -1, dtype=int)
    if n_proto > 0 and len(anchor_ids) == n_total:
        cluster_anchor[:n_proto] = np.asarray(anchor_ids[:n_proto], dtype=int)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        ax, ay = cluster_anchor[rx], cluster_anchor[ry]
        if ax != -1 and ay != -1 and ax != ay:
            return
        if rank[rx] < rank[ry]:
            rx, ry = ry, rx
        parent[ry] = rx
        if rank[rx] == rank[ry]:
            rank[rx] += 1
        if ax == -1 and ay != -1:
            cluster_anchor[rx] = ay

    weighted_edges: List[Tuple[float, int, int]] = []
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            weight = float(ss_weight[i, j])
            conf = float(ss_conf[i, j])
            if weight >= ss_thr and conf >= min_conf:
                weighted_edges.append((weight, n_proto + i, n_proto + j))
    for proto_idx in range(n_proto):
        for sample_idx in range(n_samples):
            weight = float(sp_weight[sample_idx, proto_idx])
            conf = float(sp_conf[sample_idx, proto_idx]) if sp_conf.size > 0 else 0.0
            if weight >= sp_thr and conf >= min_conf:
                weighted_edges.append((weight, int(proto_idx), n_proto + sample_idx))
    for i in range(n_proto):
        for j in range(i + 1, n_proto):
            weight = float(pp_weight[i, j])
            if weight >= float(threshold):
                weighted_edges.append((weight, i, j))
    weighted_edges.sort(key=lambda item: item[0], reverse=True)
    for _, i, j in weighted_edges:
        union(int(i), int(j))
    roots = np.array([find(i) for i in range(n_total)], dtype=int)
    _, labels = np.unique(roots, return_inverse=True)
    stats = {
        'graph_backend': 'confidence_graph',
        'graph_edge_count': int(len(weighted_edges)),
        'graph_kept_ratio': float(len(weighted_edges) / max(1, (n_samples * max(0, n_samples - 1)) // 2 + n_samples * n_proto)),
        'graph_high_confidence_ratio': float(graph_payload.get('high_confidence_ratio', 0.0)),
        'graph_proto_gated_off_ratio': float(graph_payload.get('proto_gated_off_ratio', 1.0)),
        'graph_edge_type_counts': graph_payload.get('edge_type_counts', {}),
    }
    return labels.astype(int), stats


def mine_high_confidence_pseudolabels(
    records: Sequence[Mapping[str, Any]],
    sample_cluster_labels: Sequence[int],
    sample_similarity: np.ndarray,
    graph_payload: Optional[Mapping[str, Any]],
    args,
) -> Dict[str, Any]:
    labels = np.asarray(sample_cluster_labels, dtype=int)
    sim = np.asarray(sample_similarity, dtype=np.float32)
    if labels.size == 0 or sim.size == 0:
        return {'records': [], 'labels': np.zeros((0,), dtype=int), 'cluster_confidences': {}, 'selected_count': 0}
    ss_conf = np.asarray(graph_payload.get('ss_confidence', np.zeros_like(sim)), dtype=np.float32) if graph_payload else np.zeros_like(sim, dtype=np.float32)
    min_size = int(getattr(args, 'tta_min_cluster_size', 2))
    max_size = int(getattr(args, 'tta_max_cluster_size', 8))
    min_conf = float(getattr(args, 'tta_min_confidence', 0.62))
    selected_records: List[Mapping[str, Any]] = []
    selected_labels: List[int] = []
    cluster_confidences: Dict[int, float] = {}
    next_label = 0
    for cid in np.unique(labels).tolist():
        member_idx = np.where(labels == int(cid))[0]
        size = int(member_idx.size)
        if size < min_size or size > max_size:
            continue
        if size == 1:
            continue
        intra_sim = sim[np.ix_(member_idx, member_idx)]
        intra_conf = ss_conf[np.ix_(member_idx, member_idx)] if ss_conf.shape == sim.shape else np.zeros_like(intra_sim, dtype=np.float32)
        mask = ~np.eye(size, dtype=bool)
        mean_sim = float(np.mean(np.clip((intra_sim[mask] + 1.0) * 0.5, 0.0, 1.0))) if np.any(mask) else 0.0
        mean_conf = float(np.mean(intra_conf[mask])) if np.any(mask) else 0.0
        cluster_score = 0.65 * mean_sim + 0.35 * mean_conf
        cluster_confidences[int(cid)] = float(cluster_score)
        if cluster_score < min_conf:
            continue
        for idx in member_idx.tolist():
            selected_records.append(records[int(idx)])
            selected_labels.append(int(next_label))
        next_label += 1
    return {
        'records': selected_records,
        'labels': np.asarray(selected_labels, dtype=int),
        'cluster_confidences': cluster_confidences,
        'selected_count': int(len(selected_labels)),
    }


def _extract_test_embeddings_and_records(
    encoder: nn.Module,
    dataset_full,
    dataset_name: str,
    transform: T.Compose,
    args,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    if len(test_ds) == 0:
        return np.zeros((0, 0), dtype=np.float32), []
    loader = make_loader(
        test_ds,
        transform,
        args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers),
        prefetch_factor=int(args.prefetch_factor),
    )
    raw_feats = extract_embeddings(encoder, loader, args.device).astype(np.float32)
    return raw_feats, _metadata_to_records(test_ds.metadata)


def _run_fixed_route_clustering_from_features(
    raw_feats: np.ndarray,
    test_records: Sequence[Mapping[str, Any]],
    args,
    route_name: str,
    prototype_memory: Optional[PrototypeMemory],
    reranker: Optional[LocalFeatureReranker],
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]],
    qe_k: int,
    eps: float,
    alpha_ss: float,
    alpha_id: float,
    discovery_cluster_backend: str,
    discovery_mutual_topk: int,
    discovery_min_sim: float,
) -> Dict[str, Any]:
    feats_qe = query_expansion(raw_feats, k=int(qe_k), alpha=args.qe_alpha)
    route_cache = _build_test_route_cache(
        feats_qe=feats_qe,
        test_records=test_records,
        route_name=str(route_name),
        prototype_memory=prototype_memory,
        reranker=reranker,
        exemplar_bank=exemplar_bank,
        args=args,
        alpha_ss=float(alpha_ss),
        alpha_id=float(alpha_id),
    )
    sim_all = np.asarray(route_cache['sim_all'], dtype=np.float32)
    n_proto = int(route_cache['n_proto'])
    anchor_ids = np.asarray(route_cache['anchor_ids'], dtype=int)
    sample_cluster_labels, cluster_labels_all, route_debug, rescue_stats = _cluster_route_graph(
        sim_all=sim_all,
        n_proto=n_proto,
        anchor_ids=anchor_ids,
        eps=float(eps),
        cluster_backend='legacy',
        discovery_cluster_backend=str(discovery_cluster_backend),
        discovery_mutual_topk=int(discovery_mutual_topk),
        discovery_min_sim=float(discovery_min_sim),
        rescue_max_cluster_size=int(getattr(args, 'rescue_max_cluster_size', 1)),
        rescue_proto_threshold=float(getattr(args, 'rescue_proto_threshold', 0.68)),
        rescue_proto_margin=float(getattr(args, 'rescue_proto_margin', 0.12)),
        rescue_consistency=float(getattr(args, 'rescue_consistency', 0.75)),
        prototype_first_route=bool(getattr(args, 'prototype_first_route', False)),
        prototype_first_threshold=float(getattr(args, 'prototype_first_threshold', 0.60)),
        prototype_first_margin=float(getattr(args, 'prototype_first_margin', 0.08)),
        confidence_graph=None,
    )
    metrics = _analyze_unified_prediction(
        sample_cluster_labels=sample_cluster_labels,
        cluster_labels_all=cluster_labels_all,
        n_proto=n_proto,
        anchor_labels_for_union=anchor_ids,
    )
    metrics.update(route_debug)
    metrics.update(rescue_stats)
    sample_global_sim = feats_qe.dot(feats_qe.T).astype(np.float32)
    reciprocal_support = _reciprocal_support_matrix(sample_global_sim, topk=10)
    local_scores = getattr(route_cache.get('rerank_stats'), 'sample_sample_local_scores', None)
    if local_scores is None or np.asarray(local_scores).shape != sample_global_sim.shape:
        local_scores = np.zeros_like(sample_global_sim, dtype=np.float32)
    else:
        local_scores = np.asarray(local_scores, dtype=np.float32)
    route_cache.update(
        {
            'raw_feats': np.asarray(raw_feats, dtype=np.float32),
            'qe_feats': np.asarray(feats_qe, dtype=np.float32),
            'sample_global_sim': sample_global_sim,
            'sample_reciprocal_support': reciprocal_support.astype(np.float32),
            'sample_local_scores': local_scores.astype(np.float32),
            'sample_cluster_labels': np.asarray(sample_cluster_labels, dtype=np.int32),
            'cluster_labels_all': np.asarray(cluster_labels_all, dtype=np.int32),
            'effective_cluster_backend': 'legacy',
            'effective_discovery_cluster_backend': str(discovery_cluster_backend),
            'effective_discovery_mutual_topk': int(discovery_mutual_topk),
        }
    )
    return {
        'route': str(route_name),
        'eps': float(eps),
        'qe_k': int(qe_k),
        'rerank_alpha_ss': float(alpha_ss),
        'rerank_alpha_id': float(alpha_id),
        'discovery_cluster_backend': str(discovery_cluster_backend),
        'cluster_backend': 'legacy',
        'score': float('nan'),
        'cache': route_cache,
        'debug': metrics,
    }


def build_texas_consensus_pseudolabels(
    encoder: nn.Module,
    dataset_full,
    transform: T.Compose,
    args,
    reranker: Optional[LocalFeatureReranker],
) -> Dict[str, Any]:
    raw_feats, test_records = _extract_test_embeddings_and_records(
        encoder=encoder,
        dataset_full=dataset_full,
        dataset_name='TexasHornedLizards',
        transform=transform,
        args=args,
    )
    if raw_feats.size == 0 or not test_records:
        return {'records': [], 'labels': np.zeros((0,), dtype=np.int32), 'selected_count': 0, 'debug': {}}
    strict_runs = [
        {'name': 'A', 'eps': 0.31, 'qe_k': 1, 'alpha_ss': 0.00},
        {'name': 'B', 'eps': 0.34, 'qe_k': 1, 'alpha_ss': 0.00},
        {'name': 'C', 'eps': 0.37, 'qe_k': 2, 'alpha_ss': 0.00},
    ]
    run_outputs: List[Dict[str, Any]] = []
    for cfg in strict_runs:
        result = _run_fixed_route_clustering_from_features(
            raw_feats=raw_feats,
            test_records=test_records,
            args=args,
            route_name='pure',
            prototype_memory=None,
            reranker=reranker,
            exemplar_bank=None,
            qe_k=int(cfg['qe_k']),
            eps=float(cfg['eps']),
            alpha_ss=float(cfg['alpha_ss']),
            alpha_id=0.0,
            discovery_cluster_backend='average_link',
            discovery_mutual_topk=0,
            discovery_min_sim=float(getattr(args, 'discovery_min_sim', 0.0)),
        )
        result['run_name'] = str(cfg['name'])
        run_outputs.append(result)
    n = len(test_records)
    votes = np.zeros((n, n), dtype=np.int16)
    avg_global = np.zeros((n, n), dtype=np.float32)
    avg_recip = np.zeros((n, n), dtype=np.float32)
    avg_local = np.zeros((n, n), dtype=np.float32)
    local_available = False
    run_summaries: List[Dict[str, Any]] = []
    for result in run_outputs:
        labels = np.asarray(result['cache']['sample_cluster_labels'], dtype=np.int32)
        same = labels[:, None] == labels[None, :]
        votes += same.astype(np.int16)
        avg_global += np.asarray(result['cache']['sample_global_sim'], dtype=np.float32)
        avg_recip += np.asarray(result['cache']['sample_reciprocal_support'], dtype=np.float32)
        local_scores = np.asarray(result['cache']['sample_local_scores'], dtype=np.float32)
        avg_local += np.clip((local_scores + 1.0) * 0.5, 0.0, 1.0)
        local_available = local_available or bool(np.any(local_scores > 0.0))
        run_summaries.append(
            {
                'run': str(result.get('run_name', '')),
                'eps': float(result['eps']),
                'qe_k': int(result['qe_k']),
                'alpha_ss': float(result['rerank_alpha_ss']),
                'cluster_count': int(result['debug'].get('cluster_count', 0)),
                'singleton_ratio': float(result['debug'].get('singleton_ratio', float('nan'))),
                'largest_cluster_ratio': float(result['debug'].get('largest_cluster_ratio', float('nan'))),
            }
        )
    avg_global /= max(1, len(run_outputs))
    avg_recip /= max(1, len(run_outputs))
    avg_local /= max(1, len(run_outputs))
    high_conf_edges = votes >= 2
    np.fill_diagonal(high_conf_edges, True)
    parent = np.arange(n, dtype=int)
    rank = np.zeros((n,), dtype=int)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        if rank[rx] < rank[ry]:
            rx, ry = ry, rx
        parent[ry] = rx
        if rank[rx] == rank[ry]:
            rank[rx] += 1

    for i in range(n):
        for j in range(i + 1, n):
            if bool(high_conf_edges[i, j]):
                union(i, j)
    roots = np.array([find(i) for i in range(n)], dtype=int)
    _, comp_labels = np.unique(roots, return_inverse=True)
    selected_records: List[Mapping[str, Any]] = []
    selected_labels: List[int] = []
    kept_cluster_debug: List[Dict[str, Any]] = []
    rejected_cluster_debug: List[Dict[str, Any]] = []
    rejection_counts: Dict[str, int] = {
        'size': 0,
        'global_similarity': 0,
        'reciprocal_ratio': 0,
        'local_ratio': 0,
        'confidence': 0,
    }
    next_label = 0
    for cid in np.unique(comp_labels).tolist():
        member_idx = np.where(comp_labels == int(cid))[0]
        size = int(member_idx.size)
        if size < int(getattr(args, 'tta_min_cluster_size', 2)) or size > int(getattr(args, 'tta_max_cluster_size', 8)):
            rejection_counts['size'] += 1
            continue
        pair_mask = np.triu(np.ones((size, size), dtype=bool), k=1)
        if not np.any(pair_mask):
            rejection_counts['size'] += 1
            continue
        intra_global = avg_global[np.ix_(member_idx, member_idx)]
        intra_recip = avg_recip[np.ix_(member_idx, member_idx)]
        intra_local = avg_local[np.ix_(member_idx, member_idx)]
        intra_votes = votes[np.ix_(member_idx, member_idx)]
        mean_global = float(np.mean(np.clip((intra_global[pair_mask] + 1.0) * 0.5, 0.0, 1.0)))
        reciprocal_ratio = float(np.mean(intra_recip[pair_mask] >= 0.80))
        local_ratio = float(np.mean(intra_local[pair_mask] >= 0.60)) if local_available else float('nan')
        vote_ratio = float(np.mean(intra_votes[pair_mask] >= 2))
        local_term = local_ratio if local_available and np.isfinite(local_ratio) else 0.70
        cluster_confidence = float(
            0.35 * mean_global
            + 0.25 * reciprocal_ratio
            + 0.20 * vote_ratio
            + 0.20 * local_term
        )
        strict_pass = (
            mean_global >= 0.78
            and reciprocal_ratio >= 0.80
            and (not local_available or local_ratio >= 0.60)
        )
        relaxed_pass = (
            cluster_confidence >= float(getattr(args, 'tta_min_confidence', 0.78))
            and mean_global >= 0.75
            and reciprocal_ratio >= 0.75
            and vote_ratio >= 0.70
            and (not local_available or local_ratio >= 0.55)
        )
        if not strict_pass and not relaxed_pass:
            reason = 'confidence'
            if mean_global < 0.75:
                reason = 'global_similarity'
            elif reciprocal_ratio < 0.75:
                reason = 'reciprocal_ratio'
            elif local_available and local_ratio < 0.55:
                reason = 'local_ratio'
            rejection_counts[reason] += 1
            rejected_cluster_debug.append(
                {
                    'component_id': int(cid),
                    'size': int(size),
                    'mean_global_similarity': mean_global,
                    'reciprocal_ratio': reciprocal_ratio,
                    'local_ratio': local_ratio,
                    'vote_ratio': vote_ratio,
                    'cluster_confidence': cluster_confidence,
                    'reason': reason,
                }
            )
            continue
        for idx in member_idx.tolist():
            selected_records.append(test_records[int(idx)])
            selected_labels.append(int(next_label))
        kept_cluster_debug.append(
            {
                'cluster_id': int(next_label),
                'size': int(size),
                'mean_global_similarity': mean_global,
                'reciprocal_ratio': reciprocal_ratio,
                'local_ratio': local_ratio,
                'vote_ratio': vote_ratio,
                'cluster_confidence': cluster_confidence,
                'selection_mode': 'strict' if strict_pass else 'relaxed',
            }
        )
        next_label += 1
    debug = {
        'stage': 'texas_consensus',
        'strict_runs': run_summaries,
        'consensus_edge_count': int(np.sum(np.triu(high_conf_edges, k=1))),
        'candidate_component_count': int(len(np.unique(comp_labels))),
        'kept_component_count': int(next_label),
        'selected_count': int(len(selected_labels)),
        'coverage_ratio': float(len(selected_labels) / max(1, len(test_records))),
        'strict_kept_cluster_count': int(sum(1 for item in kept_cluster_debug if str(item.get('selection_mode')) == 'strict')),
        'relaxed_kept_cluster_count': int(sum(1 for item in kept_cluster_debug if str(item.get('selection_mode')) == 'relaxed')),
        'rejection_counts': rejection_counts,
        'kept_clusters': kept_cluster_debug,
        'rejected_clusters_preview': rejected_cluster_debug[:25],
    }
    _save_debug_json(args, 'TexasHornedLizards', 'texas_consensus_debug.jsonl', debug)
    return {
        'records': selected_records,
        'labels': np.asarray(selected_labels, dtype=np.int32),
        'selected_count': int(len(selected_labels)),
        'debug': debug,
        'raw_feats': raw_feats,
        'test_records': test_records,
        'baseline_run': run_outputs[1] if len(run_outputs) >= 2 else None,
    }


def compute_cluster_geometry_metrics(
    sample_cluster_labels: Sequence[int],
    sample_similarity: np.ndarray,
) -> Dict[str, float]:
    labels = np.asarray(sample_cluster_labels, dtype=int)
    sim = np.asarray(sample_similarity, dtype=np.float32)
    if labels.size == 0 or sim.size == 0:
        return {
            'intra_cluster_distance_mean': float('nan'),
            'inter_cluster_center_distance_min': float('nan'),
            'compactness_score': float('nan'),
            'separation_score': float('nan'),
            'non_singleton_cluster_count': 0,
        }
    unique_labels = np.unique(labels)
    intra_distances: List[float] = []
    cluster_members: List[np.ndarray] = []
    non_singleton_count = 0
    for cid in unique_labels.tolist():
        member_idx = np.where(labels == int(cid))[0]
        if member_idx.size <= 1:
            continue
        non_singleton_count += 1
        cluster_members.append(member_idx)
        block = sim[np.ix_(member_idx, member_idx)]
        pair_mask = np.triu(np.ones(block.shape, dtype=bool), k=1)
        if np.any(pair_mask):
            intra_distances.append(float(np.mean(1.0 - np.clip(block[pair_mask], -1.0, 1.0))))
    intra_mean = float(np.mean(intra_distances)) if intra_distances else float('nan')
    inter_min = float('nan')
    if len(cluster_members) >= 2:
        inter_distances: List[float] = []
        for i in range(len(cluster_members)):
            for j in range(i + 1, len(cluster_members)):
                cross_block = sim[np.ix_(cluster_members[i], cluster_members[j])]
                if cross_block.size == 0:
                    continue
                mean_cross_sim = float(np.mean(np.clip(cross_block, -1.0, 1.0)))
                inter_distances.append(float(1.0 - mean_cross_sim))
        if inter_distances:
            inter_min = float(np.min(np.asarray(inter_distances, dtype=np.float32)))
    compactness_score = float(max(0.0, 1.0 - intra_mean)) if np.isfinite(intra_mean) else float('nan')
    separation_score = float(max(0.0, inter_min)) if np.isfinite(inter_min) else float('nan')
    return {
        'intra_cluster_distance_mean': intra_mean,
        'inter_cluster_center_distance_min': inter_min,
        'compactness_score': compactness_score,
        'separation_score': separation_score,
        'non_singleton_cluster_count': int(non_singleton_count),
    }


def mine_texas_hard_positive_pairs(
    records: Sequence[Mapping[str, Any]],
    sample_cluster_labels: Sequence[int],
    sample_global_similarity: np.ndarray,
    reciprocal_support: np.ndarray,
    local_scores: np.ndarray,
) -> Dict[str, Any]:
    labels = np.asarray(sample_cluster_labels, dtype=int)
    global_sim = np.asarray(sample_global_similarity, dtype=np.float32)
    recip = np.asarray(reciprocal_support, dtype=np.float32)
    local = np.asarray(local_scores, dtype=np.float32)
    if labels.size == 0 or global_sim.size == 0:
        return {'pairs': [], 'mined_pair_count': 0, 'accepted_pair_count': 0, 'pair_confidence_quantiles': {}}
    pairs: List[Dict[str, Any]] = []
    confidences: List[float] = []
    for cid in np.unique(labels).tolist():
        member_idx = np.where(labels == int(cid))[0]
        if member_idx.size < 2:
            continue
        block = global_sim[np.ix_(member_idx, member_idx)]
        pair_mask = np.triu(np.ones(block.shape, dtype=bool), k=1)
        if not np.any(pair_mask):
            continue
        cluster_mean = float(np.mean(np.clip((block[pair_mask] + 1.0) * 0.5, 0.0, 1.0)))
        for i_pos in range(member_idx.size):
            for j_pos in range(i_pos + 1, member_idx.size):
                i = int(member_idx[i_pos])
                j = int(member_idx[j_pos])
                global_score = float(np.clip((global_sim[i, j] + 1.0) * 0.5, 0.0, 1.0))
                recip_score = float(recip[i, j])
                local_score = float(np.clip((local[i, j] + 1.0) * 0.5, 0.0, 1.0))
                if global_score > max(0.0, cluster_mean - 0.06):
                    continue
                if recip_score < 0.80:
                    continue
                if local_score < 0.65:
                    continue
                pair_conf = float(0.30 * global_score + 0.35 * recip_score + 0.35 * local_score)
                confidences.append(pair_conf)
                pairs.append({
                    'index_i': i,
                    'index_j': j,
                    'path_i': str(records[i].get('path', '')),
                    'path_j': str(records[j].get('path', '')),
                    'global_score': global_score,
                    'reciprocal_score': recip_score,
                    'local_score': local_score,
                    'pair_confidence': pair_conf,
                    'cluster_id': int(cid),
                })
    pairs.sort(key=lambda item: item['pair_confidence'], reverse=True)
    quantiles = {}
    if confidences:
        conf_arr = np.asarray(confidences, dtype=np.float32)
        quantiles = {
            'p10': float(np.percentile(conf_arr, 10)),
            'p50': float(np.percentile(conf_arr, 50)),
            'p90': float(np.percentile(conf_arr, 90)),
        }
    return {
        'pairs': pairs,
        'mined_pair_count': int(len(pairs)),
        'accepted_pair_count': int(len(pairs)),
        'pair_confidence_quantiles': quantiles,
    }


def adapt_encoder_on_pseudolabels(
    encoder: nn.Module,
    root: str,
    records: Sequence[Mapping[str, Any]],
    pseudo_labels: Sequence[int],
    transform: T.Compose,
    args,
    device: str,
    freeze_backbone: bool = True,
    arcface_weight: float = 1.0,
    triplet_weight: float = 0.0,
    triplet_margin: float = 0.2,
    weight_decay: float = 0.0,
    debug_dataset_name: Optional[str] = None,
    freeze_mode: str = 'head_only',
    head_lr: Optional[float] = None,
    backbone_lr: Optional[float] = None,
    supplemental_positive_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    hard_pair_weight: float = 0.0,
) -> Dict[str, Any]:
    labels = np.asarray(pseudo_labels, dtype=int)
    if labels.size == 0 or len(set(labels.tolist())) <= 1:
        return {'adapted': False, 'reason': 'insufficient_pseudolabels'}
    dataset = PseudoLabelImageDataset(root=root, records=records, labels=labels, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=int(getattr(args, 'tta_batch_size', 16)),
        shuffle=True,
        **_loader_runtime_kwargs(
            num_workers=int(getattr(args, 'num_workers', 0)),
            pin_memory=bool(getattr(args, 'pin_memory', True)),
            persistent_workers=bool(getattr(args, 'persistent_workers', True)),
            prefetch_factor=int(getattr(args, 'prefetch_factor', 2)),
        ),
    )
    encoder.train()
    original_requires_grad = {id(p): bool(p.requires_grad) for p in encoder.parameters()}
    effective_freeze_mode = str(freeze_mode if freeze_mode is not None else ('head_only' if freeze_backbone else 'full_encoder'))
    trainable_head_params, trainable_backbone_params, head_param_count, backbone_param_count, selected_backbone_modules = _split_encoder_trainable_groups(
        encoder,
        freeze_mode=effective_freeze_mode,
    )
    num_classes = int(len(np.unique(labels)))
    use_arcface_head = float(arcface_weight) > 0.0
    if use_arcface_head:
        head = SubCenterArcFace(
            num_classes=num_classes,
            embedding_dim=int(getattr(args, 'embedding_dim', 256)),
            k=int(max(1, getattr(args, 'arcface_subcenters', 2))),
            margin=float(getattr(args, 'arcface_margin', 0.5)),
            scale=float(getattr(args, 'arcface_scale', 30.0)),
        ).to(device)
    else:
        head = nn.Linear(int(getattr(args, 'embedding_dim', 256)), num_classes).to(device)
    head_params = list(trainable_head_params) + list(head.parameters())
    param_groups = []
    if head_params:
        param_groups.append({
            'params': head_params,
            'lr': float(head_lr if head_lr is not None else getattr(args, 'tta_head_lr', getattr(args, 'tta_lr', 1e-4))),
        })
    if trainable_backbone_params:
        param_groups.append({
            'params': list(trainable_backbone_params),
            'lr': float(backbone_lr if backbone_lr is not None else getattr(args, 'tta_backbone_lr', max(1e-6, float(getattr(args, 'tta_lr', 1e-4)) * 0.1))),
        })
    optimizer = torch.optim.Adam(param_groups, weight_decay=float(weight_decay))
    scaler = _make_grad_scaler(device, bool(getattr(args, 'use_amp', False)))
    loss_history: List[float] = []
    arcface_history: List[float] = []
    triplet_history: List[float] = []
    pair_history: List[float] = []
    epoch_summaries: List[Dict[str, Any]] = []
    pair_path_to_index = {str(rec.get('path', '')): idx for idx, rec in enumerate(records)}
    pair_index_map: Dict[int, List[int]] = {}
    accepted_hard_pairs = 0
    for pair in supplemental_positive_pairs or []:
        i = pair_path_to_index.get(str(pair.get('path_i', '')), None)
        j = pair_path_to_index.get(str(pair.get('path_j', '')), None)
        if i is None or j is None:
            raw_i = pair.get('index_i')
            raw_j = pair.get('index_j')
            if raw_i is not None and 0 <= int(raw_i) < len(records):
                i = int(raw_i)
            if raw_j is not None and 0 <= int(raw_j) < len(records):
                j = int(raw_j)
        if i is None or j is None:
            continue
        i = int(i)
        j = int(j)
        pair_index_map.setdefault(i, []).append(j)
        pair_index_map.setdefault(j, []).append(i)
        accepted_hard_pairs += 1
    try:
        for epoch_idx in range(max(1, int(getattr(args, 'tta_epochs', 1)))):
            epoch_loss: List[float] = []
            epoch_arcface: List[float] = []
            epoch_triplet: List[float] = []
            epoch_pair: List[float] = []
            for imgs, batch_labels, batch_indices in loader:
                imgs = imgs.to(device, non_blocking=True)
                batch_labels = batch_labels.to(device, non_blocking=True)
                batch_indices_np = np.asarray(batch_indices.cpu().numpy(), dtype=int)
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    with _autocast_context(device, bool(getattr(args, 'use_amp', False))):
                        emb = encoder(imgs)
                        if use_arcface_head:
                            logits = head(emb, batch_labels)
                            loss_arcface = arcface_loss(logits, batch_labels)
                        else:
                            logits = head(F.normalize(emb, dim=1))
                            loss_arcface = F.cross_entropy(logits, batch_labels)
                        loss_triplet = batch_hard_triplet_loss(emb, batch_labels, margin=float(triplet_margin))
                        loss_pair = emb.sum() * 0.0
                        if pair_index_map and float(hard_pair_weight) > 0.0:
                            pos_terms: List[torch.Tensor] = []
                            index_to_local = {int(ds_idx): pos for pos, ds_idx in enumerate(batch_indices_np.tolist())}
                            for ds_i, local_i in index_to_local.items():
                                neighbors = pair_index_map.get(int(ds_i), [])
                                for ds_j in neighbors:
                                    local_j = index_to_local.get(int(ds_j))
                                    if local_j is not None and local_j > local_i:
                                        cos_ij = F.cosine_similarity(emb[local_i:local_i + 1], emb[local_j:local_j + 1]).mean()
                                        pos_terms.append(1.0 - cos_ij)
                            if pos_terms:
                                loss_pair = torch.stack(pos_terms).mean()
                        loss = (
                            float(arcface_weight) * loss_arcface
                            + float(triplet_weight) * loss_triplet
                            + float(hard_pair_weight) * loss_pair
                        )
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    emb = encoder(imgs)
                    if use_arcface_head:
                        logits = head(emb, batch_labels)
                        loss_arcface = arcface_loss(logits, batch_labels)
                    else:
                        logits = head(F.normalize(emb, dim=1))
                        loss_arcface = F.cross_entropy(logits, batch_labels)
                    loss_triplet = batch_hard_triplet_loss(emb, batch_labels, margin=float(triplet_margin))
                    loss_pair = emb.sum() * 0.0
                    if pair_index_map and float(hard_pair_weight) > 0.0:
                        pos_terms = []
                        index_to_local = {int(ds_idx): pos for pos, ds_idx in enumerate(batch_indices_np.tolist())}
                        for ds_i, local_i in index_to_local.items():
                            neighbors = pair_index_map.get(int(ds_i), [])
                            for ds_j in neighbors:
                                local_j = index_to_local.get(int(ds_j))
                                if local_j is not None and local_j > local_i:
                                    cos_ij = F.cosine_similarity(emb[local_i:local_i + 1], emb[local_j:local_j + 1]).mean()
                                    pos_terms.append(1.0 - cos_ij)
                        if pos_terms:
                            loss_pair = torch.stack(pos_terms).mean()
                    loss = (
                        float(arcface_weight) * loss_arcface
                        + float(triplet_weight) * loss_triplet
                        + float(hard_pair_weight) * loss_pair
                    )
                    loss.backward()
                    optimizer.step()
                loss_history.append(float(loss.item()))
                arcface_history.append(float(loss_arcface.item()))
                triplet_history.append(float(loss_triplet.item()))
                pair_history.append(float(loss_pair.item()))
                epoch_loss.append(float(loss.item()))
                epoch_arcface.append(float(loss_arcface.item()))
                epoch_triplet.append(float(loss_triplet.item()))
                epoch_pair.append(float(loss_pair.item()))
            epoch_summary = {
                'epoch': int(epoch_idx + 1),
                'loss_mean': float(np.mean(epoch_loss)) if epoch_loss else float('nan'),
                'arcface_loss_mean': float(np.mean(epoch_arcface)) if epoch_arcface else float('nan'),
                'triplet_loss_mean': float(np.mean(epoch_triplet)) if epoch_triplet else float('nan'),
                'pair_positive_loss_mean': float(np.mean(epoch_pair)) if epoch_pair else float('nan'),
                'num_batches': int(len(epoch_loss)),
                'freeze_mode': str(effective_freeze_mode),
                'trainable_backbone_param_count': int(backbone_param_count),
                'trainable_head_param_count': int(head_param_count + sum(p.numel() for p in head.parameters())),
                'selected_backbone_modules': list(selected_backbone_modules),
            }
            epoch_summaries.append(epoch_summary)
            if debug_dataset_name:
                _save_debug_json(
                    args,
                    debug_dataset_name,
                    'tta_debug.jsonl',
                    {'stage': 'adapt_epoch', **epoch_summary},
                )
    finally:
        for param in encoder.parameters():
            param.requires_grad = original_requires_grad.get(id(param), True)
        head.cpu()
        del head
        encoder.eval()
    return {
        'adapted': True,
        'pseudo_samples': int(labels.size),
        'pseudo_classes': int(num_classes),
        'loss_mean': float(np.mean(loss_history)) if loss_history else float('nan'),
        'arcface_loss_mean': float(np.mean(arcface_history)) if arcface_history else float('nan'),
        'triplet_loss_mean': float(np.mean(triplet_history)) if triplet_history else float('nan'),
        'pair_positive_loss_mean': float(np.mean(pair_history)) if pair_history else float('nan'),
        'freeze_mode': str(effective_freeze_mode),
        'trainable_backbone_param_count': int(backbone_param_count),
        'trainable_head_param_count': int(head_param_count + sum(p.numel() for p in head.parameters())),
        'selected_backbone_modules': list(selected_backbone_modules),
        'accepted_hard_pair_count': int(accepted_hard_pairs),
        'epoch_summaries': epoch_summaries,
    }


def rerun_clustering_after_adaptation(
    encoder: nn.Module,
    dataset_full,
    dataset_name: str,
    transform: T.Compose,
    args,
    prototype_memory: Optional[PrototypeMemory],
    reranker: Optional[LocalFeatureReranker],
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]],
    fallback_eps: float,
    fallback_k: int,
    fixed_search: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    if fixed_search:
        raw_feats, test_records = _extract_test_embeddings_and_records(
            encoder=encoder,
            dataset_full=dataset_full,
            dataset_name=dataset_name,
            transform=transform,
            args=args,
        )
        best_choice: Optional[Dict[str, Any]] = None
        for cfg in fixed_search:
            choice = _run_fixed_route_clustering_from_features(
                raw_feats=raw_feats,
                test_records=test_records,
                args=args,
                route_name=str(cfg.get('route', 'pure')),
                prototype_memory=(prototype_memory if str(cfg.get('route', 'pure')) == 'hybrid' else None),
                reranker=reranker,
                exemplar_bank=exemplar_bank,
                qe_k=int(cfg.get('qe_k', fallback_k)),
                eps=float(cfg.get('eps', fallback_eps)),
                alpha_ss=float(cfg.get('alpha_ss', getattr(args, 'rerank_alpha_ss', 0.0))),
                alpha_id=float(cfg.get('alpha_id', getattr(args, 'rerank_alpha_id', 0.0))),
                discovery_cluster_backend=str(cfg.get('backend', getattr(args, 'discovery_cluster_backend', 'average_link'))),
                discovery_mutual_topk=int(cfg.get('mutual_topk', getattr(args, 'discovery_mutual_topk', 0))),
                discovery_min_sim=float(cfg.get('min_sim', getattr(args, 'discovery_min_sim', 0.0))),
            )
            metrics = choice.get('debug', {})
            geometry_metrics = compute_cluster_geometry_metrics(
                sample_cluster_labels=np.asarray(choice['cache'].get('sample_cluster_labels', np.zeros((0,), dtype=np.int32)), dtype=np.int32),
                sample_similarity=np.asarray(choice['cache'].get('final_sample_sim', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
            )
            metrics.update(geometry_metrics)
            sample_count = max(1.0, float(metrics.get('discovery_count', 0)) + float(metrics.get('anchor_attached_count', 0)))
            cluster_count_ratio = float(metrics.get('cluster_count', 0)) / sample_count
            compactness_penalty = float(metrics.get('intra_cluster_distance_mean', 1.0)) if np.isfinite(float(metrics.get('intra_cluster_distance_mean', float('nan')))) else 1.0
            separation_bonus = float(metrics.get('separation_score', 0.0)) if np.isfinite(float(metrics.get('separation_score', float('nan')))) else 0.0
            choice['score'] = float(
                -1.50 * float(metrics.get('singleton_ratio', 1.0))
                -0.80 * float(metrics.get('largest_cluster_ratio', 1.0))
                -0.35 * cluster_count_ratio
                -0.45 * compactness_penalty
                +0.30 * separation_bonus
            )
            _save_debug_json(args, dataset_name, 'texas_consensus_debug.jsonl', {
                'stage': 'texas_rerun_choice',
                'route': str(choice.get('route', 'pure')),
                'eps': float(choice.get('eps', fallback_eps)),
                'qe_k': int(choice.get('qe_k', fallback_k)),
                'alpha_ss': float(choice.get('rerank_alpha_ss', 0.0)),
                'score': float(choice.get('score', float('nan'))),
                'singleton_ratio': float(metrics.get('singleton_ratio', float('nan'))),
                'cluster_count': int(metrics.get('cluster_count', 0)),
                'cluster_count_ratio': float(cluster_count_ratio),
                'largest_cluster_ratio': float(metrics.get('largest_cluster_ratio', float('nan'))),
                'intra_cluster_distance_mean': float(metrics.get('intra_cluster_distance_mean', float('nan'))),
                'inter_cluster_center_distance_min': float(metrics.get('inter_cluster_center_distance_min', float('nan'))),
                'compactness_score': float(metrics.get('compactness_score', float('nan'))),
                'separation_score': float(metrics.get('separation_score', float('nan'))),
            })
            if best_choice is None or float(choice['score']) > float(best_choice['score']):
                best_choice = choice
        if best_choice is not None:
            return best_choice
    return select_test_time_route_params(
        encoder=encoder,
        dataset_full=dataset_full,
        dataset_name=dataset_name,
        transform=transform,
        args=args,
        prototype_memory=prototype_memory,
        reranker=reranker,
        exemplar_bank=exemplar_bank,
        fallback_eps=fallback_eps,
        fallback_k=fallback_k,
    )


def tta_enabled_for_dataset(args, dataset_name: str) -> bool:
    if not bool(getattr(args, 'tta_enable', False)):
        return False
    enabled_datasets = _parse_dataset_name_set(str(getattr(args, 'tta_datasets', '')))
    if not enabled_datasets:
        return True
    return str(dataset_name) in enabled_datasets


def maybe_apply_test_time_adaptation(
    encoder: nn.Module,
    dataset_full,
    dataset_name: str,
    transform: T.Compose,
    args,
    prototype_memory: Optional[PrototypeMemory],
    reranker: Optional[LocalFeatureReranker],
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]],
    fallback_eps: float,
    fallback_k: int,
    base_choice: Dict[str, Any],
) -> Dict[str, Any]:
    if not tta_enabled_for_dataset(args, dataset_name):
        return base_choice
    print(f'  TTAFlow -> dataset={dataset_name} | enabled=True | mode=generic')
    cache = base_choice.get('cache')
    if not isinstance(cache, Mapping):
        return base_choice
    test_records = list(cache.get('test_records', []))
    sample_cluster_labels = np.asarray(cache.get('sample_cluster_labels', np.zeros((0,), dtype=np.int32)), dtype=np.int32)
    final_sample_sim = np.asarray(cache.get('final_sample_sim', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32)
    confidence_graph = cache.get('confidence_graph')
    mined = mine_high_confidence_pseudolabels(
        records=test_records,
        sample_cluster_labels=sample_cluster_labels,
        sample_similarity=final_sample_sim,
        graph_payload=confidence_graph,
        args=args,
    )
    tta_debug: Dict[str, Any] = {
        'dataset': str(dataset_name),
        'stage': 'pseudo_label_mining',
        'selected_count': int(mined.get('selected_count', 0)),
        'cluster_confidences': {
            str(k): float(v) for k, v in dict(mined.get('cluster_confidences', {})).items()
        },
    }
    if int(mined.get('selected_count', 0)) <= 1:
        tta_debug['adapted'] = False
        tta_debug['reason'] = 'insufficient_pseudolabels'
        _save_debug_json(args, dataset_name, 'tta_debug.jsonl', tta_debug)
        return base_choice
    adapt_stats = adapt_encoder_on_pseudolabels(
        encoder=encoder,
        root=str(getattr(dataset_full, 'root', getattr(args, 'root', ''))),
        records=mined.get('records', []),
        pseudo_labels=mined.get('labels', np.zeros((0,), dtype=np.int32)),
        transform=transform,
        args=args,
        device=str(args.device),
        debug_dataset_name=str(dataset_name),
    )
    tta_debug.update({'stage': 'adaptation', **adapt_stats})
    _save_debug_json(args, dataset_name, 'tta_debug.jsonl', tta_debug)
    if not bool(adapt_stats.get('adapted', False)):
        return base_choice
    rerun_choice = rerun_clustering_after_adaptation(
        encoder=encoder,
        dataset_full=dataset_full,
        dataset_name=dataset_name,
        transform=transform,
        args=args,
        prototype_memory=prototype_memory,
        reranker=reranker,
        exemplar_bank=exemplar_bank,
        fallback_eps=float(base_choice.get('eps', fallback_eps)),
        fallback_k=int(base_choice.get('qe_k', fallback_k)),
    )
    compare_debug = {
        'dataset': str(dataset_name),
        'stage': 'adapt_compare',
        'base_score': float(base_choice.get('score', float('-inf'))),
        'rerun_score': float(rerun_choice.get('score', float('-inf'))),
        'base_route': str(base_choice.get('route', 'pure')),
        'rerun_route': str(rerun_choice.get('route', 'pure')),
    }
    _save_debug_json(args, dataset_name, 'tta_debug.jsonl', compare_debug)
    base_score = float(base_choice.get('score', float('-inf')))
    rerun_score = float(rerun_choice.get('score', float('-inf')))
    if not np.isfinite(base_score) and np.isfinite(rerun_score):
        return rerun_choice
    if np.isfinite(rerun_score) and rerun_score > base_score:
        print(
            f'  TTASelect -> dataset={dataset_name} | base_score={base_score:.4f} | '
            f'rerun_score={rerun_score:.4f} | keeping=adapted'
        )
        return rerun_choice
    print(
        f'  TTASelect -> dataset={dataset_name} | base_score={base_score:.4f} | '
        f'rerun_score={rerun_score:.4f} | keeping=base'
    )
    return base_choice


def run_texas_single_round_tta(
    encoder: nn.Module,
    dataset_full,
    transform: T.Compose,
    args,
    reranker: Optional[LocalFeatureReranker],
) -> Dict[str, Any]:
    texas_search_grid = [
        {'route': 'pure', 'eps': float(eps), 'qe_k': int(qe_k), 'alpha_ss': float(alpha_ss), 'alpha_id': 0.0, 'backend': 'average_link', 'mutual_topk': 0}
        for eps in (0.32, 0.34, 0.36, 0.38)
        for qe_k in (1, 2)
        for alpha_ss in (0.00, 0.05)
    ]
    raw_feats, test_records = _extract_test_embeddings_and_records(
        encoder=encoder,
        dataset_full=dataset_full,
        dataset_name='TexasHornedLizards',
        transform=transform,
        args=args,
    )
    baseline_choice = _run_fixed_route_clustering_from_features(
        raw_feats=raw_feats,
        test_records=test_records,
        args=args,
        route_name='pure',
        prototype_memory=None,
        reranker=reranker,
        exemplar_bank=None,
        qe_k=1,
        eps=0.34,
        alpha_ss=0.0,
        alpha_id=0.0,
        discovery_cluster_backend='average_link',
        discovery_mutual_topk=0,
        discovery_min_sim=float(getattr(args, 'discovery_min_sim', 0.0)),
    )
    baseline_metrics = dict(baseline_choice.get('debug', {}))
    baseline_geometry = compute_cluster_geometry_metrics(
        sample_cluster_labels=np.asarray(baseline_choice['cache'].get('sample_cluster_labels', np.zeros((0,), dtype=np.int32)), dtype=np.int32),
        sample_similarity=np.asarray(baseline_choice['cache'].get('final_sample_sim', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
    )
    baseline_metrics.update(baseline_geometry)
    baseline_sample_count = max(1.0, float(baseline_metrics.get('discovery_count', 0)) + float(baseline_metrics.get('anchor_attached_count', 0)))
    baseline_cluster_count_ratio = float(baseline_metrics.get('cluster_count', 0)) / baseline_sample_count
    baseline_choice['score'] = float(
        -1.50 * float(baseline_metrics.get('singleton_ratio', 1.0))
        -0.80 * float(baseline_metrics.get('largest_cluster_ratio', 1.0))
        -0.35 * baseline_cluster_count_ratio
        -0.45 * (float(baseline_metrics.get('intra_cluster_distance_mean', 1.0)) if np.isfinite(float(baseline_metrics.get('intra_cluster_distance_mean', float('nan')))) else 1.0)
        +0.30 * (float(baseline_metrics.get('separation_score', 0.0)) if np.isfinite(float(baseline_metrics.get('separation_score', float('nan')))) else 0.0)
    )
    _save_debug_json(args, 'TexasHornedLizards', 'texas_consensus_debug.jsonl', {
        'stage': 'texas_baseline',
        'route': 'pure',
        'eps': 0.34,
        'qe_k': 1,
        'alpha_ss': 0.0,
        'alpha_id': 0.0,
        'singleton_ratio': float(baseline_metrics.get('singleton_ratio', float('nan'))),
        'cluster_count': int(baseline_metrics.get('cluster_count', 0)),
        'cluster_count_ratio': float(baseline_cluster_count_ratio),
        'largest_cluster_ratio': float(baseline_metrics.get('largest_cluster_ratio', float('nan'))),
        'cluster_size_p90': float(baseline_metrics.get('cluster_size_p90', float('nan'))),
        'intra_cluster_distance_mean': float(baseline_metrics.get('intra_cluster_distance_mean', float('nan'))),
        'inter_cluster_center_distance_min': float(baseline_metrics.get('inter_cluster_center_distance_min', float('nan'))),
        'compactness_score': float(baseline_metrics.get('compactness_score', float('nan'))),
        'separation_score': float(baseline_metrics.get('separation_score', float('nan'))),
    })
    consensus = build_texas_consensus_pseudolabels(
        encoder=encoder,
        dataset_full=dataset_full,
        transform=transform,
        args=args,
        reranker=reranker,
    )
    if int(consensus.get('selected_count', 0)) <= 1:
        return baseline_choice
    hard_pairs = mine_texas_hard_positive_pairs(
        records=consensus.get('test_records', []),
        sample_cluster_labels=np.asarray(consensus.get('baseline_run', {}).get('cache', {}).get('sample_cluster_labels', np.zeros((0,), dtype=np.int32)), dtype=np.int32) if consensus.get('baseline_run') else np.zeros((0,), dtype=np.int32),
        sample_global_similarity=np.asarray(consensus.get('baseline_run', {}).get('cache', {}).get('sample_global_sim', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32) if consensus.get('baseline_run') else np.zeros((0, 0), dtype=np.float32),
        reciprocal_support=np.asarray(consensus.get('baseline_run', {}).get('cache', {}).get('sample_reciprocal_support', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32) if consensus.get('baseline_run') else np.zeros((0, 0), dtype=np.float32),
        local_scores=np.asarray(consensus.get('baseline_run', {}).get('cache', {}).get('sample_local_scores', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32) if consensus.get('baseline_run') else np.zeros((0, 0), dtype=np.float32),
    )
    _save_debug_json(args, 'TexasHornedLizards', 'texas_consensus_debug.jsonl', {
        'stage': 'texas_hard_pairs',
        'mined_pair_count': int(hard_pairs.get('mined_pair_count', 0)),
        'accepted_pair_count': int(hard_pairs.get('accepted_pair_count', 0)),
        'pair_confidence_quantiles': dict(hard_pairs.get('pair_confidence_quantiles', {})),
        'pair_preview': list(hard_pairs.get('pairs', []))[:25],
    })
    state_before = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    adapt_stats = adapt_encoder_on_pseudolabels(
        encoder=encoder,
        root=str(getattr(dataset_full, 'root', getattr(args, 'root', ''))),
        records=consensus.get('records', []),
        pseudo_labels=consensus.get('labels', np.zeros((0,), dtype=np.int32)),
        transform=transform,
        args=args,
        device=str(args.device),
        freeze_backbone=True,
        arcface_weight=0.3,
        triplet_weight=0.7,
        triplet_margin=0.2,
        weight_decay=1e-5,
        debug_dataset_name='TexasHornedLizards',
        freeze_mode=str(getattr(args, 'tta_freeze_mode', 'last_stage')),
        head_lr=float(getattr(args, 'tta_head_lr', 2e-5)),
        backbone_lr=float(getattr(args, 'tta_backbone_lr', 2e-6)),
        supplemental_positive_pairs=(hard_pairs.get('pairs', []) if bool(getattr(args, 'tta_use_hard_pairs', False)) else None),
        hard_pair_weight=float(getattr(args, 'tta_hard_pair_weight', 0.15)),
    )
    _save_debug_json(args, 'TexasHornedLizards', 'texas_consensus_debug.jsonl', {
        'stage': 'texas_adaptation',
        'pseudo_selected_count': int(consensus.get('selected_count', 0)),
        'pseudo_cluster_count': int(len(np.unique(np.asarray(consensus.get('labels', np.zeros((0,), dtype=np.int32)), dtype=np.int32)))) if int(consensus.get('selected_count', 0)) > 0 else 0,
        **adapt_stats,
    })
    rerun_choice = rerun_clustering_after_adaptation(
        encoder=encoder,
        dataset_full=dataset_full,
        dataset_name='TexasHornedLizards',
        transform=transform,
        args=args,
        prototype_memory=None,
        reranker=reranker,
        exemplar_bank=None,
        fallback_eps=0.34,
        fallback_k=1,
        fixed_search=texas_search_grid,
    )
    rerun_metrics = dict(rerun_choice.get('debug', {}))
    rerun_geometry = compute_cluster_geometry_metrics(
        sample_cluster_labels=np.asarray(rerun_choice['cache'].get('sample_cluster_labels', np.zeros((0,), dtype=np.int32)), dtype=np.int32),
        sample_similarity=np.asarray(rerun_choice['cache'].get('final_sample_sim', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
    )
    rerun_metrics.update(rerun_geometry)
    rerun_sample_count = max(1.0, float(rerun_metrics.get('discovery_count', 0)) + float(rerun_metrics.get('anchor_attached_count', 0)))
    rerun_cluster_count_ratio = float(rerun_metrics.get('cluster_count', 0)) / rerun_sample_count
    success_conditions = [
        float(rerun_metrics.get('singleton_ratio', 1.0)) < float(baseline_metrics.get('singleton_ratio', 1.0)),
        int(rerun_metrics.get('cluster_count', 10**9)) < int(baseline_metrics.get('cluster_count', 10**9)),
        float(rerun_metrics.get('largest_cluster_ratio', 1.0)) <= max(0.08, float(baseline_metrics.get('largest_cluster_ratio', 1.0)) + 0.01),
        float(rerun_metrics.get('cluster_size_p90', float('-inf'))) > float(baseline_metrics.get('cluster_size_p90', float('-inf'))),
        float(rerun_metrics.get('singleton_ratio', 1.0)) <= float(baseline_metrics.get('singleton_ratio', 1.0)) - 0.03,
    ]
    hard_fail = (
        float(rerun_metrics.get('largest_cluster_ratio', 1.0)) > 0.08
        or int(rerun_metrics.get('cluster_count', 10**9)) > int(baseline_metrics.get('cluster_count', 10**9))
        or float(rerun_metrics.get('singleton_ratio', 1.0)) > float(baseline_metrics.get('singleton_ratio', 1.0)) - 0.03
    )
    keep_adapted = (sum(1 for x in success_conditions if x) >= 3) and not hard_fail
    _save_debug_json(args, 'TexasHornedLizards', 'texas_consensus_debug.jsonl', {
        'stage': 'texas_adapt_compare',
        'baseline_singleton_ratio': float(baseline_metrics.get('singleton_ratio', float('nan'))),
        'adapt_singleton_ratio': float(rerun_metrics.get('singleton_ratio', float('nan'))),
        'baseline_cluster_count': int(baseline_metrics.get('cluster_count', 0)),
        'adapt_cluster_count': int(rerun_metrics.get('cluster_count', 0)),
        'baseline_cluster_count_ratio': float(baseline_cluster_count_ratio),
        'adapt_cluster_count_ratio': float(rerun_cluster_count_ratio),
        'baseline_largest_cluster_ratio': float(baseline_metrics.get('largest_cluster_ratio', float('nan'))),
        'adapt_largest_cluster_ratio': float(rerun_metrics.get('largest_cluster_ratio', float('nan'))),
        'baseline_cluster_size_p90': float(baseline_metrics.get('cluster_size_p90', float('nan'))),
        'adapt_cluster_size_p90': float(rerun_metrics.get('cluster_size_p90', float('nan'))),
        'baseline_intra_cluster_distance_mean': float(baseline_metrics.get('intra_cluster_distance_mean', float('nan'))),
        'adapt_intra_cluster_distance_mean': float(rerun_metrics.get('intra_cluster_distance_mean', float('nan'))),
        'baseline_inter_cluster_center_distance_min': float(baseline_metrics.get('inter_cluster_center_distance_min', float('nan'))),
        'adapt_inter_cluster_center_distance_min': float(rerun_metrics.get('inter_cluster_center_distance_min', float('nan'))),
        'baseline_compactness_score': float(baseline_metrics.get('compactness_score', float('nan'))),
        'adapt_compactness_score': float(rerun_metrics.get('compactness_score', float('nan'))),
        'baseline_separation_score': float(baseline_metrics.get('separation_score', float('nan'))),
        'adapt_separation_score': float(rerun_metrics.get('separation_score', float('nan'))),
        'success_condition_count': int(sum(1 for x in success_conditions if x)),
        'hard_fail': bool(hard_fail),
        'keep_adapted': bool(keep_adapted),
    })
    if keep_adapted:
        print('  TexasTTA -> keeping adapted encoder and adapted pure clustering.')
        return rerun_choice
    encoder.load_state_dict(state_before)
    encoder.eval()
    print('  TexasTTA -> reverting to fixed baseline.')
    return baseline_choice


def _train_arcface_epoch(
    encoder: nn.Module,
    arcface_head: nn.Module,
    prototype_memory: PrototypeMemory,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: str,
    use_amp: bool,
    triplet_weight: float = 0.0,
    triplet_margin: float = 0.2,
) -> Tuple[float, float, int]:
    encoder.train()
    total_loss = 0.0
    total_arcface = 0.0
    n_batches = 0
    for imgs, labels in train_loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with _autocast_context(device, bool(use_amp)):
                emb = encoder(imgs)
                logits = arcface_head(emb, labels)
                loss_arcface = arcface_loss(logits, labels)
                loss_triplet = batch_hard_triplet_loss(emb, labels, margin=float(triplet_margin))
                loss = loss_arcface + float(triplet_weight) * loss_triplet
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            emb = encoder(imgs)
            logits = arcface_head(emb, labels)
            loss_arcface = arcface_loss(logits, labels)
            loss_triplet = batch_hard_triplet_loss(emb, labels, margin=float(triplet_margin))
            loss = loss_arcface + float(triplet_weight) * loss_triplet
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            prototype_memory.update(emb.float().detach(), labels)
        total_loss += float(loss.item())
        total_arcface += float(loss_arcface.item())
        n_batches += 1
    return total_loss, total_arcface, n_batches


class PKSampler(torch.utils.data.Sampler):
    """
    Sampler that ensures each batch contains P identities, and each identity has K samples.
    """
    def __init__(
        self,
        labels: np.ndarray,
        p: int = 8,
        k: int = 2,
        group_keys: Optional[Sequence[Any]] = None,
        group_sampling_mode: str = 'diverse',
    ):
        self.p = p
        self.k = k
        self.labels = labels
        self.group_keys = list(group_keys) if group_keys is not None else None
        self.group_sampling_mode = str(group_sampling_mode or 'diverse').strip().lower()
        self.label_to_indices = {}
        for idx, lbl in enumerate(labels):
            if lbl not in self.label_to_indices:
                self.label_to_indices[lbl] = []
            self.label_to_indices[lbl].append(idx)
        self.unique_labels = list(self.label_to_indices.keys())
        self.batch_size = p * k

    def _sample_indices(self, lbl: int) -> List[int]:
        indices = list(self.label_to_indices[lbl])
        if len(indices) == 0:
            return []
        if self.group_keys is None or self.k <= 1:
            if len(indices) >= self.k:
                return random.sample(indices, self.k)
            return random.choices(indices, k=self.k)

        group_to_indices: Dict[str, List[int]] = {}
        for idx in indices:
            raw_key = self.group_keys[int(idx)]
            key = str(raw_key or '').strip().lower()
            group_to_indices.setdefault(key, []).append(int(idx))
        nonempty_groups = [g for g in group_to_indices.keys() if g not in {'', 'unknown', 'nan', 'none'}]
        diverse_groups = list(nonempty_groups) if len(nonempty_groups) >= 2 else list(group_to_indices.keys())
        chosen: List[int] = []
        if self.group_sampling_mode == 'prefer_same' and len(diverse_groups) >= 1:
            weights = [max(1, len(group_to_indices[group])) for group in diverse_groups]
            anchor_group = random.choices(diverse_groups, weights=weights, k=1)[0]
            anchor_indices = [int(idx) for idx in group_to_indices.get(anchor_group, [])]
            if len(anchor_indices) >= self.k:
                return random.sample(anchor_indices, self.k)
            if anchor_indices:
                chosen.extend(anchor_indices)
                while len(chosen) < int(self.k):
                    chosen.append(int(random.choice(anchor_indices)))
                return chosen[: int(self.k)]
        if self.group_sampling_mode == 'prefer_same_soft' and len(diverse_groups) >= 1:
            weights = [max(1, len(group_to_indices[group])) for group in diverse_groups]
            anchor_group = random.choices(diverse_groups, weights=weights, k=1)[0]
            anchor_indices = [int(idx) for idx in group_to_indices.get(anchor_group, [])]
            other_groups = [group for group in diverse_groups if group != anchor_group]
            if anchor_indices:
                chosen.append(int(random.choice(anchor_indices)))
                if int(self.k) >= 2:
                    use_same_side = len(other_groups) == 0 or random.random() < 0.65
                    if use_same_side:
                        same_pool = [idx for idx in anchor_indices if idx not in set(chosen)]
                        if same_pool:
                            chosen.append(int(random.choice(same_pool)))
                        elif other_groups:
                            other_group = random.choice(other_groups)
                            chosen.append(int(random.choice(group_to_indices[other_group])))
                    elif other_groups:
                        other_group = random.choice(other_groups)
                        chosen.append(int(random.choice(group_to_indices[other_group])))
                remaining = int(self.k) - len(chosen)
                if remaining > 0:
                    pool = [int(idx) for idx in indices if int(idx) not in set(chosen)]
                    if len(pool) >= remaining:
                        chosen.extend(random.sample(pool, remaining))
                    elif len(pool) > 0:
                        chosen.extend(pool)
                        chosen.extend(random.choices(indices, k=int(self.k) - len(chosen)))
                    else:
                        chosen.extend(random.choices(indices, k=remaining))
                return chosen[: int(self.k)]
        if len(diverse_groups) >= 2:
            random.shuffle(diverse_groups)
            seed_groups = diverse_groups[: min(int(self.k), len(diverse_groups))]
            for group in seed_groups:
                chosen.append(int(random.choice(group_to_indices[group])))
        remaining = int(self.k) - len(chosen)
        if remaining > 0:
            pool = [int(idx) for idx in indices if int(idx) not in set(chosen)]
            if len(pool) >= remaining:
                chosen.extend(random.sample(pool, remaining))
            elif len(pool) > 0:
                chosen.extend(pool)
                chosen.extend(random.choices(indices, k=int(self.k) - len(chosen)))
            else:
                chosen.extend(random.choices(indices, k=remaining))
        return chosen[: int(self.k)]

    def __iter__(self):
        # We define one "epoch" as going through all unique labels
        random.shuffle(self.unique_labels)
        for i in range(0, len(self.unique_labels), self.p):
            # Sample P labels
            p_labels = self.unique_labels[i:i + self.p]
            if len(p_labels) < self.p: # Padding or discarding small last batch
                # Fill with random labels from the beginning
                p_labels = p_labels + random.sample(self.unique_labels, self.p - len(p_labels))
            
            batch_indices = []
            for lbl in p_labels:
                batch_indices.extend(self._sample_indices(lbl))
            
            # Shuffle within the batch to avoid bias
            random.shuffle(batch_indices)
            yield from batch_indices

    def __len__(self):
        # Total batches = ceil(N_labels / P)
        return (len(self.unique_labels) + self.p - 1) // self.p * self.batch_size


def make_train_loader(ds, transform: T.Compose, p: int, k: int, num_workers: int,
                      identity_encoder: Optional[IdentityLabelEncoder] = None,
                      seed: Optional[int] = None,
                      pin_memory: bool = True,
                      persistent_workers: bool = True,
                      prefetch_factor: int = 2,
                      image_preprocess=None,
                      group_keys: Optional[Sequence[Any]] = None,
                      group_sampling_mode: str = 'diverse',
                      return_records: bool = False):
    if hasattr(ds, 'set_transform'):
        ds.set_transform(None)
    torch_ds = WildlifeTorchDataset(
        ds,
        transform=transform,
        identity_encoder=identity_encoder,
        image_preprocess=image_preprocess,
        return_record=bool(return_records),
    )
    sampler = PKSampler(
        torch_ds.labels,
        p=p,
        k=k,
        group_keys=group_keys,
        group_sampling_mode=group_sampling_mode,
    )
    generator = None
    worker_init_fn = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        worker_init_fn = _seed_worker
    return DataLoader(
        torch_ds,
        batch_size=p * k,
        sampler=sampler,
        drop_last=True,
        worker_init_fn=worker_init_fn,
        generator=generator,
        **_loader_runtime_kwargs(
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        ),
    )


def make_loader(ds, transform: T.Compose, batch_size: int, shuffle: bool, num_workers: int,
                identity_encoder: Optional[IdentityLabelEncoder] = None, drop_last: bool = False,
                seed: Optional[int] = None,
                pin_memory: bool = True,
                persistent_workers: bool = True,
                prefetch_factor: int = 2,
                image_preprocess=None):
    if hasattr(ds, 'set_transform'):
        ds.set_transform(None)
    generator = None
    worker_init_fn = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        worker_init_fn = _seed_worker
    return DataLoader(
        WildlifeTorchDataset(ds, transform=transform, identity_encoder=identity_encoder, image_preprocess=image_preprocess),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        worker_init_fn=worker_init_fn,
        generator=generator,
        **_loader_runtime_kwargs(
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        ),
    )


def _metadata_to_records(metadata: pd.DataFrame) -> List[Dict[str, Any]]:
    if metadata is None or len(metadata) == 0:
        return []
    path_col = 'path' if 'path' in metadata.columns else 'image_path'
    image_col = 'image_id' if 'image_id' in metadata.columns else path_col
    records: List[Dict[str, Any]] = []
    for _, row in metadata.iterrows():
        records.append(
            {
                'image_id': row.get(image_col),
                'path': row.get(path_col),
            }
        )
    return records


def _loader_runtime_kwargs(
    num_workers: int,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        'num_workers': int(num_workers),
        'pin_memory': bool(pin_memory and torch.cuda.is_available()),
    }
    if int(num_workers) > 0:
        kwargs['persistent_workers'] = bool(persistent_workers)
        kwargs['prefetch_factor'] = max(2, int(prefetch_factor))
    return kwargs


def _records_from_loader_dataset(dataset: Any) -> List[Dict[str, Any]]:
    if dataset is None:
        return []
    if isinstance(dataset, ConcatDataset):
        records: List[Dict[str, Any]] = []
        for sub_dataset in dataset.datasets:
            records.extend(_records_from_loader_dataset(sub_dataset))
        return records
    base_dataset = getattr(dataset, 'ds', dataset)
    metadata = getattr(base_dataset, 'metadata', None)
    if metadata is None:
        return []
    return _metadata_to_records(metadata)


def build_identity_exemplar_bank(
    encoder: nn.Module,
    wl_dataset,
    transform: T.Compose,
    identity_encoder: IdentityLabelEncoder,
    prototype_memory: PrototypeMemory,
    device: str,
    eval_batch_size: int,
    num_workers: int,
    seed: int,
    max_representatives: int = 6,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
) -> Dict[int, List[Dict[str, Any]]]:
    if wl_dataset is None or len(wl_dataset) == 0:
        return {}
    max_representatives = max(1, int(max_representatives))
    original_transform = getattr(wl_dataset, 'transform', None)
    try:
        wl_dataset.set_transform(None)
        torch_ds = WildlifeTorchDataset(wl_dataset, transform=transform, identity_encoder=identity_encoder)
        loader = DataLoader(
            torch_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            worker_init_fn=_seed_worker if seed is not None else None,
            generator=(torch.Generator().manual_seed(int(seed)) if seed is not None else None),
            **_loader_runtime_kwargs(
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
            ),
        )
        feats = extract_embeddings(encoder, loader, device)
        if feats.size == 0:
            return {}
        labels = np.asarray(torch_ds.labels, dtype=int)
        records = _metadata_to_records(torch_ds.ds.metadata)
        proto, proto_labels = prototype_memory.normalized_prototypes()
        proto_np = proto.detach().cpu().numpy()
        label_values = proto_labels.detach().cpu().numpy().astype(int)
        exemplar_bank: Dict[int, List[Dict[str, Any]]] = {}
        for proto_idx, label in enumerate(label_values.tolist()):
            member_idx = np.where(labels == int(label))[0]
            if member_idx.size == 0:
                continue
            sims = feats[member_idx].dot(proto_np[proto_idx])
            ranked_local = np.argsort(sims)[::-1][:max_representatives]
            chosen_idx = member_idx[ranked_local]
            exemplar_bank[int(label)] = [
                {
                    'image_id': records[int(idx)].get('image_id'),
                    'path': records[int(idx)].get('path'),
                    'score': float(sims[int(rank_pos)]),
                }
                for rank_pos, idx in zip(ranked_local.tolist(), chosen_idx.tolist())
            ]
        return exemplar_bank
    finally:
        if hasattr(wl_dataset, 'set_transform'):
            wl_dataset.set_transform(original_transform)


def _maybe_fuse_unified_similarity(
    similarity: np.ndarray,
    sample_records: Sequence[Mapping[str, Any]],
    proto_labels: np.ndarray,
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]],
    reranker: Optional[LocalFeatureReranker],
    rerank_topk: int,
    rerank_topid: int,
    rerank_alpha_ss: float,
    rerank_alpha_id: float,
    identity_local_agg: str,
    identity_local_topk: int,
    rerank_id_margin_low: float,
    rerank_id_margin_high: float,
    rerank_id_top1_low_scale: float,
    rerank_id_top1_high_boost: float,
    rerank_id_non_top1_scale: float,
) -> Tuple[np.ndarray, Optional[Any]]:
    if reranker is None or not reranker.is_enabled() or not sample_records:
        return similarity, None
    fused, stats = fuse_similarity_with_local_rerank(
        similarity,
        sample_records=sample_records,
        proto_labels=np.asarray(proto_labels, dtype=int).tolist(),
        exemplar_bank=exemplar_bank,
        reranker=reranker,
        topk=int(rerank_topk),
        topid=int(rerank_topid),
        alpha_ss=float(rerank_alpha_ss),
        alpha_id=float(rerank_alpha_id),
        identity_agg=str(identity_local_agg),
        identity_topk=int(identity_local_topk),
        id_margin_low=float(rerank_id_margin_low),
        id_margin_high=float(rerank_id_margin_high),
        id_top1_low_scale=float(rerank_id_top1_low_scale),
        id_top1_high_boost=float(rerank_id_top1_high_boost),
        id_non_top1_scale=float(rerank_id_non_top1_scale),
        enable_identity=True,
    )
    return fused, stats


def compute_proto_top1(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    prototype_memory: PrototypeMemory,
    device: str,
    cached_eval: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    if val_loader is None:
        return None
    proto, proto_labels = prototype_memory.normalized_prototypes()
    if proto.shape[0] == 0:
        return None
    eval_data = cached_eval if cached_eval is not None else extract_embeddings_and_labels(encoder, val_loader, device)
    if eval_data is None:
        return None
    feats = torch.from_numpy(np.asarray(eval_data['features'], dtype=np.float32)).to(device)
    labels = torch.from_numpy(np.asarray(eval_data['labels'], dtype=np.int64)).to(device)
    sims = torch.mm(feats, proto.t())
    pred = proto_labels[sims.argmax(dim=1)]
    total = int(labels.numel())
    if total == 0:
        return None
    correct = int((pred == labels).sum().item())
    return correct / float(total)


def compute_val_known_proto_nce(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    prototype_memory: PrototypeMemory,
    device: str,
    temperature: float,
    cached_eval: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    if val_loader is None:
        return None
    eval_data = cached_eval if cached_eval is not None else extract_embeddings_and_labels(encoder, val_loader, device)
    if eval_data is None:
        return None
    feats = torch.from_numpy(np.asarray(eval_data['features'], dtype=np.float32)).to(device)
    labels = torch.from_numpy(np.asarray(eval_data['labels'], dtype=np.int64)).to(device)
    return float(proto_nce_loss(feats, labels, prototype_memory, temperature=temperature).item())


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
    reranker: Optional[LocalFeatureReranker] = None,
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    rerank_topk: int = 20,
    rerank_topid: int = 5,
    rerank_alpha_ss: float = 0.05,
    rerank_alpha_id: float = 0.20,
    identity_local_agg: str = 'top3_mean',
    identity_local_topk: int = 3,
    rerank_id_margin_low: float = 0.03,
    rerank_id_margin_high: float = 0.10,
    rerank_id_top1_low_scale: float = 0.50,
    rerank_id_top1_high_boost: float = 1.25,
    rerank_id_non_top1_scale: float = 0.0,
    prototype_first_route: bool = False,
    prototype_first_threshold: float = 0.60,
    prototype_first_margin: float = 0.08,
    cached_eval: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[float], Dict[float, float]]:
    """Unified validation metric: ARI after constrained clustering on (prototypes + val samples)."""
    if val_loader is None:
        return None, {}
    proto, proto_labels = prototype_memory.normalized_prototypes()
    if proto.shape[0] == 0:
        return None, {}

    eval_data = cached_eval if cached_eval is not None else extract_embeddings_and_labels(encoder, val_loader, device)
    if eval_data is None:
        return None, {}
    val_feats = np.asarray(eval_data['features'], dtype=np.float32)
    val_gt = np.asarray(eval_data['labels'], dtype=int)
    sample_records = list(eval_data.get('records', []))
    if sample_records and len(sample_records) != int(val_feats.shape[0]):
        print(
            f'      [ValGap] Warning: sample_records={len(sample_records)} '
            f'!= val_samples={int(val_feats.shape[0])}; disabling local fusion for val-gap selection.'
        )
        sample_records = []

    val_feats_qe = query_expansion(val_feats, k=qe_k, alpha=qe_alpha)
    proto_np = proto.detach().cpu().numpy()
    all_nodes = np.vstack([proto_np, val_feats_qe])
    sim = all_nodes.dot(all_nodes.T)

    anchor_ids = np.concatenate([
        proto_labels.detach().cpu().numpy().astype(int),
        -np.ones((val_feats_qe.shape[0],), dtype=int),
    ])
    sim_eval_base, _ = _maybe_fuse_unified_similarity(
        sim,
        sample_records=sample_records,
        proto_labels=anchor_ids[:proto_np.shape[0]],
        exemplar_bank=exemplar_bank,
        reranker=reranker,
        rerank_topk=rerank_topk,
        rerank_topid=rerank_topid,
        rerank_alpha_ss=rerank_alpha_ss,
        rerank_alpha_id=rerank_alpha_id,
        identity_local_agg=identity_local_agg,
        identity_local_topk=identity_local_topk,
        rerank_id_margin_low=rerank_id_margin_low,
        rerank_id_margin_high=rerank_id_margin_high,
        rerank_id_top1_low_scale=rerank_id_top1_low_scale,
        rerank_id_top1_high_boost=rerank_id_top1_high_boost,
        rerank_id_non_top1_scale=rerank_id_non_top1_scale,
    )
    eval_eps_unique = sorted(set(float(v) for v in cluster_eps_values))
    if not eval_eps_unique:
        return None, {}

    per_eps_scores: Dict[float, float] = {}
    for eps in eval_eps_unique:
        if bool(prototype_first_route):
            sample_cluster_labels, _, _ = _prototype_first_cluster(
                sim_all=sim_eval_base,
                n_proto=proto_np.shape[0],
                threshold=eps_to_similarity_threshold(eps),
                anchor_ids=anchor_ids,
                attach_threshold=float(prototype_first_threshold),
                attach_margin=float(prototype_first_margin),
            )
        else:
            cluster_labels = run_constrained_hclust(
                sim_eval_base,
                threshold=eps_to_similarity_threshold(eps),
                anchor_ids=anchor_ids,
            )
            sample_cluster_labels = cluster_labels[proto_np.shape[0]:]
        per_eps_scores[eps] = float(adjusted_rand_score(val_gt, sample_cluster_labels))

    mean_gap = float(np.mean(list(per_eps_scores.values()))) if per_eps_scores else None
    return mean_gap, per_eps_scores


def _safe_percentile(values: np.ndarray, q: float) -> float:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return float('nan')
    return float(np.percentile(arr, float(q)))


def _format_top_counts(labels: np.ndarray, topk: int = 5) -> str:
    arr = np.asarray(labels, dtype=int)
    if arr.size == 0:
        return ''
    unique_labels, counts = np.unique(arr, return_counts=True)
    order = np.argsort(-counts)
    parts = []
    for idx in order[:max(1, int(topk))]:
        parts.append(f'{int(unique_labels[int(idx)])}:{int(counts[int(idx)])}')
    return ','.join(parts)


def _compute_ari_structure_diagnostics(gt_labels: np.ndarray, pred_labels: np.ndarray) -> Dict[str, float]:
    gt_arr = np.asarray(gt_labels, dtype=int)
    pred_arr = np.asarray(pred_labels, dtype=int)
    if gt_arr.size == 0 or pred_arr.size == 0:
        return {
            'split_rate': float('nan'),
            'merge_rate': float('nan'),
            'singleton_ratio': float('nan'),
        }
    gt_splits: List[int] = []
    for gt in np.unique(gt_arr).tolist():
        mask = gt_arr == int(gt)
        gt_splits.append(max(0, len(np.unique(pred_arr[mask])) - 1))
    pred_merges: List[int] = []
    pred_sizes: List[int] = []
    for pred in np.unique(pred_arr).tolist():
        mask = pred_arr == int(pred)
        pred_sizes.append(int(np.sum(mask)))
        pred_merges.append(max(0, len(np.unique(gt_arr[mask])) - 1))
    singleton_ratio = float(np.mean(np.asarray(pred_sizes, dtype=np.float32) == 1)) if pred_sizes else float('nan')
    return {
        'split_rate': float(np.mean(gt_splits)) if gt_splits else float('nan'),
        'merge_rate': float(np.mean(pred_merges)) if pred_merges else float('nan'),
        'singleton_ratio': singleton_ratio,
    }


def _compute_cluster_size_summary(pred_labels: np.ndarray) -> Dict[str, float]:
    pred_arr = np.asarray(pred_labels, dtype=int)
    if pred_arr.size == 0:
        return {
            'cluster_count': 0,
            'cluster_size_p10': float('nan'),
            'cluster_size_p50': float('nan'),
            'cluster_size_p90': float('nan'),
            'largest_cluster_size': 0,
            'largest_cluster_ratio': float('nan'),
            'singleton_ratio': float('nan'),
        }
    _, counts = np.unique(pred_arr, return_counts=True)
    counts = counts.astype(np.float32)
    return {
        'cluster_count': int(len(counts)),
        'cluster_size_p10': _safe_percentile(counts, 10),
        'cluster_size_p50': _safe_percentile(counts, 50),
        'cluster_size_p90': _safe_percentile(counts, 90),
        'largest_cluster_size': int(np.max(counts)) if counts.size > 0 else 0,
        'largest_cluster_ratio': float(np.max(counts) / max(1, pred_arr.size)) if counts.size > 0 else float('nan'),
        'singleton_ratio': float(np.mean(counts == 1)),
    }


def _summarize_proto_scores(sample_proto_scores: np.ndarray) -> Dict[str, float]:
    scores = np.asarray(sample_proto_scores, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        return {
            'proto_top1_p10': float('nan'),
            'proto_top1_p50': float('nan'),
            'proto_top1_p90': float('nan'),
            'proto_margin_p10': float('nan'),
            'proto_margin_p50': float('nan'),
            'proto_margin_p90': float('nan'),
        }
    if scores.shape[1] == 1:
        top1 = scores[:, 0].astype(np.float32)
        margin = np.zeros_like(top1, dtype=np.float32)
    else:
        order = np.argsort(scores, axis=1)
        top1 = scores[np.arange(scores.shape[0]), order[:, -1]].astype(np.float32)
        top2 = scores[np.arange(scores.shape[0]), order[:, -2]].astype(np.float32)
        margin = (top1 - top2).astype(np.float32)
    return {
        'proto_top1_p10': _safe_percentile(top1, 10),
        'proto_top1_p50': _safe_percentile(top1, 50),
        'proto_top1_p90': _safe_percentile(top1, 90),
        'proto_margin_p10': _safe_percentile(margin, 10),
        'proto_margin_p50': _safe_percentile(margin, 50),
        'proto_margin_p90': _safe_percentile(margin, 90),
    }


def _format_unified_debug_block(title: str, metrics: Mapping[str, Any]) -> List[str]:
    return [
        (
            f'  {title} Structure -> '
            f'anchor_attached={int(metrics.get("anchor_attached_count", 0))} '
            f'| discovery={int(metrics.get("discovery_count", 0))} '
            f'| new_clusters={int(metrics.get("new_cluster_count", 0))} '
            f'| cluster_count={int(metrics.get("cluster_count", 0))} '
            f'| singleton_ratio={float(metrics.get("singleton_ratio", float("nan"))):.4f} '
            f'| split_rate={float(metrics.get("split_rate", float("nan"))):.4f} '
            f'| merge_rate={float(metrics.get("merge_rate", float("nan"))):.4f}'
        ),
        (
            f'  {title} Clusters -> '
            f'size_p10/p50/p90={float(metrics.get("cluster_size_p10", float("nan"))):.1f}/'
            f'{float(metrics.get("cluster_size_p50", float("nan"))):.1f}/'
            f'{float(metrics.get("cluster_size_p90", float("nan"))):.1f} '
            f'| largest={int(metrics.get("largest_cluster_size", 0))} '
            f'| largest_ratio={float(metrics.get("largest_cluster_ratio", float("nan"))):.4f}'
        ),
        (
            f'  {title} Proto -> '
            f'top1_p10/p50/p90={float(metrics.get("proto_top1_p10", float("nan"))):.4f}/'
            f'{float(metrics.get("proto_top1_p50", float("nan"))):.4f}/'
            f'{float(metrics.get("proto_top1_p90", float("nan"))):.4f} '
            f'| margin_p10/p50/p90={float(metrics.get("proto_margin_p10", float("nan"))):.4f}/'
            f'{float(metrics.get("proto_margin_p50", float("nan"))):.4f}/'
            f'{float(metrics.get("proto_margin_p90", float("nan"))):.4f} '
            f'| receiver_top={metrics.get("anchor_receiver_top_labels", "") or "none"} '
            f'| sink_ratio={float(metrics.get("anchor_receiver_max_ratio", float("nan"))):.4f}'
        ),
        (
            f'  {title} Route -> '
            f'pref_attach={int(metrics.get("prototype_first_attached_count", 0))} '
            f'({float(metrics.get("prototype_first_attached_ratio", float("nan"))):.4f}) '
            f'| rescue={int(metrics.get("rescue_attached_clusters", 0))}/'
            f'{int(metrics.get("rescue_candidate_clusters", 0))} '
            f'| rescue_cons_p50={float(metrics.get("rescue_consistency_p50", float("nan"))):.4f} '
            f'| rescue_margin_p50={float(metrics.get("rescue_margin_p50", float("nan"))):.4f} '
            f'| ss_pairs={int(metrics.get("ss_pairs", 0))} '
            f'| sid_pairs={int(metrics.get("sid_pairs", 0))} '
            f'| avg_local_calls={float(metrics.get("avg_local_calls", metrics.get("avg_local_calls_per_sample", 0.0))):.2f}'
        ),
    ]


def _analyze_unified_prediction(
    sample_cluster_labels: np.ndarray,
    cluster_labels_all: np.ndarray,
    n_proto: int,
    anchor_labels_for_union: np.ndarray,
    gt_labels: Optional[np.ndarray] = None,
    masked_sample_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    sample_clusters = np.asarray(sample_cluster_labels, dtype=int)
    all_clusters = np.asarray(cluster_labels_all, dtype=int)
    anchor_union = np.asarray(anchor_labels_for_union, dtype=int)
    metrics: Dict[str, Any] = {}

    anchor_attached_mask = np.zeros((sample_clusters.shape[0],), dtype=bool)
    if n_proto > 0 and sample_clusters.size > 0:
        proto_cluster_ids = all_clusters[:n_proto]
        valid_anchor_proto = anchor_union[:n_proto] >= 0
        anchor_cluster_ids = set(proto_cluster_ids[valid_anchor_proto].tolist())
        if anchor_cluster_ids:
            anchor_attached_mask = np.isin(sample_clusters, np.array(sorted(anchor_cluster_ids), dtype=int))

    metrics['anchor_attached_count'] = int(np.sum(anchor_attached_mask))
    metrics['discovery_count'] = int(sample_clusters.shape[0] - metrics['anchor_attached_count'])
    metrics['new_cluster_count'] = int(len(np.unique(sample_clusters[~anchor_attached_mask]))) if np.any(~anchor_attached_mask) else 0
    metrics['anchor_attached_ratio'] = float(metrics['anchor_attached_count'] / max(1, sample_clusters.shape[0]))

    if np.any(anchor_attached_mask) and n_proto > 0:
        attached_cluster_ids = sample_clusters[anchor_attached_mask]
        proto_cluster_ids = all_clusters[:n_proto]
        cluster_to_anchor_label: Dict[int, int] = {}
        for cid in np.unique(attached_cluster_ids).tolist():
            proto_idx = np.where((proto_cluster_ids == int(cid)) & (anchor_union[:n_proto] >= 0))[0]
            if proto_idx.size > 0:
                cluster_to_anchor_label[int(cid)] = int(anchor_union[int(proto_idx[0])])
        attached_labels = np.array([cluster_to_anchor_label.get(int(cid), -1) for cid in attached_cluster_ids], dtype=int)
        valid_attached_labels = attached_labels[attached_labels >= 0]
        metrics['anchor_receiver_top_labels'] = _format_top_counts(valid_attached_labels, topk=5)
        if valid_attached_labels.size > 0:
            _, counts = np.unique(valid_attached_labels, return_counts=True)
            metrics['anchor_receiver_max_count'] = int(np.max(counts))
            metrics['anchor_receiver_max_ratio'] = float(np.max(counts) / max(1, valid_attached_labels.size))
        else:
            metrics['anchor_receiver_max_count'] = 0
            metrics['anchor_receiver_max_ratio'] = float('nan')
    else:
        metrics['anchor_receiver_top_labels'] = ''
        metrics['anchor_receiver_max_count'] = 0
        metrics['anchor_receiver_max_ratio'] = float('nan')

    metrics.update(_compute_cluster_size_summary(sample_clusters))

    if gt_labels is not None:
        gt_arr = np.asarray(gt_labels, dtype=int)
        metrics.update(_compute_ari_structure_diagnostics(gt_arr, sample_clusters))
        if masked_sample_mask is not None:
            masked_arr = np.asarray(masked_sample_mask, dtype=bool)
            if masked_arr.size == sample_clusters.size and np.any(masked_arr):
                metrics['masked_sample_count'] = int(np.sum(masked_arr))
                metrics['masked_anchor_attach_rate'] = float(np.mean(anchor_attached_mask[masked_arr]))
                metrics['masked_subset_ari'] = float(adjusted_rand_score(gt_arr[masked_arr], sample_clusters[masked_arr]))
            else:
                metrics['masked_sample_count'] = 0
                metrics['masked_anchor_attach_rate'] = float('nan')
                metrics['masked_subset_ari'] = float('nan')
    return metrics


def _apply_small_cluster_rescue(
    sample_cluster_labels: np.ndarray,
    cluster_labels_all: np.ndarray,
    sample_proto_scores: np.ndarray,
    anchor_labels_for_union: np.ndarray,
    n_proto: int,
    max_cluster_size: int,
    proto_threshold: float,
    proto_margin: float,
    consistency_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    sample_clusters = np.asarray(sample_cluster_labels, dtype=int).copy()
    all_clusters = np.asarray(cluster_labels_all, dtype=int).copy()
    anchor_union = np.asarray(anchor_labels_for_union, dtype=int)
    stats: Dict[str, Any] = {
        'rescue_candidate_clusters': 0,
        'rescue_attached_clusters': 0,
        'rescue_attached_samples': 0,
        'rescue_consistency_p50': float('nan'),
        'rescue_consistency_p90': float('nan'),
        'rescue_margin_p50': float('nan'),
        'rescue_margin_p90': float('nan'),
        'accepted_rescue_consistency_p50': float('nan'),
        'accepted_rescue_margin_p50': float('nan'),
    }
    if n_proto <= 0 or sample_clusters.size == 0 or sample_proto_scores.size == 0:
        return sample_clusters, all_clusters, stats
    valid_proto_mask = anchor_union[:n_proto] >= 0
    if not np.any(valid_proto_mask):
        return sample_clusters, all_clusters, stats

    proto_cluster_ids = all_clusters[:n_proto]
    anchor_cluster_ids = set(proto_cluster_ids[valid_proto_mask].tolist())
    candidate_consistencies: List[float] = []
    candidate_margins: List[float] = []
    accepted_consistencies: List[float] = []
    accepted_margins: List[float] = []

    for cid in np.unique(sample_clusters).tolist():
        cid_int = int(cid)
        if cid_int in anchor_cluster_ids:
            continue
        member_idx = np.where(sample_clusters == cid_int)[0]
        cluster_size = int(member_idx.size)
        if cluster_size == 0 or cluster_size > int(max_cluster_size):
            continue
        cluster_scores = np.asarray(sample_proto_scores[member_idx], dtype=np.float32)
        if cluster_scores.ndim != 2 or cluster_scores.shape[1] == 0:
            continue
        masked_scores = np.where(valid_proto_mask[None, :], cluster_scores, -1e9)
        mean_scores = masked_scores.mean(axis=0)
        best_proto_idx = int(np.argmax(mean_scores))
        best_score = float(mean_scores[best_proto_idx])
        if not np.isfinite(best_score) or best_score <= -1e8:
            continue
        second_score = float(np.partition(mean_scores, -2)[-2]) if int(np.sum(valid_proto_mask)) > 1 else -1.0
        margin = float(best_score - second_score)
        member_best_idx = np.argmax(masked_scores, axis=1)
        consistency = float(np.mean(member_best_idx == best_proto_idx))
        stats['rescue_candidate_clusters'] += 1
        candidate_consistencies.append(consistency)
        candidate_margins.append(margin)
        if best_score < float(proto_threshold):
            continue
        if margin < float(proto_margin):
            continue
        if consistency < float(consistency_threshold):
            continue
        target_cluster_id = int(proto_cluster_ids[best_proto_idx])
        sample_clusters[member_idx] = target_cluster_id
        all_clusters[n_proto + member_idx] = target_cluster_id
        stats['rescue_attached_clusters'] += 1
        stats['rescue_attached_samples'] += cluster_size
        accepted_consistencies.append(consistency)
        accepted_margins.append(margin)

    if candidate_consistencies:
        stats['rescue_consistency_p50'] = _safe_percentile(np.asarray(candidate_consistencies, dtype=np.float32), 50)
        stats['rescue_consistency_p90'] = _safe_percentile(np.asarray(candidate_consistencies, dtype=np.float32), 90)
    if candidate_margins:
        stats['rescue_margin_p50'] = _safe_percentile(np.asarray(candidate_margins, dtype=np.float32), 50)
        stats['rescue_margin_p90'] = _safe_percentile(np.asarray(candidate_margins, dtype=np.float32), 90)
    if accepted_consistencies:
        stats['accepted_rescue_consistency_p50'] = _safe_percentile(np.asarray(accepted_consistencies, dtype=np.float32), 50)
    if accepted_margins:
        stats['accepted_rescue_margin_p50'] = _safe_percentile(np.asarray(accepted_margins, dtype=np.float32), 50)
    return sample_clusters, all_clusters, stats


def _cluster_pure_discovery_graph(
    sample_similarity: np.ndarray,
    threshold: float,
    backend: str = 'single_link',
    mutual_topk: int = 0,
    min_sim: float = 0.0,
    precomputed_tree: Any = None, # 增加预计算树支持
) -> Tuple[np.ndarray, Dict[str, Any]]:
    sim = np.asarray(sample_similarity, dtype=np.float32).copy()
    n = int(sim.shape[0])
    stats: Dict[str, Any] = {'discovery_backend': str(backend), 'discovery_kept_pairs': 0}
    if n == 0: return np.zeros((0,), dtype=int), stats
    if n == 1: return np.zeros((1,), dtype=int), stats

    # Mutual KNN 过滤
    if int(mutual_topk) > 0:
        keep = np.eye(n, dtype=bool)
        kept_pairs = 0
        for i, j in _mutual_topk_pairs_np(sim, topk=int(mutual_topk)):
            if float(sim[i, j]) >= float(min_sim):
                keep[i, j] = True
                keep[j, i] = True
                kept_pairs += 1
        sim = np.where(keep, sim, -1.0)
        np.fill_diagonal(sim, 1.0)
        stats['discovery_kept_pairs'] = int(kept_pairs)

    backend_norm = str(backend or 'single_link').strip().lower()
    if backend_norm == 'average_link':
        # 核心提速：使用 scipy 单次建树
        dist_threshold = float(np.maximum(0.0, 1.0 - float(threshold)))
        
        if precomputed_tree is not None:
            Z = precomputed_tree
        else:
            distances = np.maximum(0.0, 1.0 - np.clip(sim, -1.0, 1.0))
            np.fill_diagonal(distances, 0.0)
            # 转换为 scipy 的 condensed 格式极速建树
            condensed_dist = ssd.squareform(distances, checks=False)
            Z = linkage(condensed_dist, method='average')
            stats['tree'] = Z # 返回树供后续复用
            
        labels = fcluster(Z, t=dist_threshold, criterion='distance')
        return np.asarray(labels, dtype=int) - 1, stats

    return run_constrained_hclust(sim, threshold=float(threshold), anchor_ids=None), stats


def _build_route_similarity_graph(
    sample_features_qe: np.ndarray,
    prototype_memory: Optional[PrototypeMemory],
    ) -> Tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    sample_features_qe = np.asarray(sample_features_qe, dtype=np.float32)
    sample_sim = sample_features_qe.dot(sample_features_qe.T)
    proto_np = np.zeros((0, 0), dtype=np.float32)
    proto_labels_np = np.zeros((0,), dtype=int)
    if prototype_memory is not None:
        proto, proto_labels = prototype_memory.normalized_prototypes()
        if proto.shape[0] > 0:
            proto_np = proto.detach().cpu().numpy().astype(np.float32)
            proto_labels_np = proto_labels.detach().cpu().numpy().astype(int)

    n_proto = int(proto_np.shape[0])
    if n_proto > 0:
        proto_sample_sim = proto_np.dot(sample_features_qe.T)
        sim_all = np.block([
            [proto_np.dot(proto_np.T), proto_sample_sim],
            [proto_sample_sim.T, sample_sim],
        ]).astype(np.float32)
    else:
        sim_all = sample_sim.astype(np.float32)
    anchor_ids = (
        np.concatenate([proto_labels_np, -np.ones((sample_features_qe.shape[0],), dtype=int)])
        if n_proto > 0
        else np.zeros((0,), dtype=int)
    )
    return sim_all, n_proto, anchor_ids, proto_labels_np


def _apply_local_fusion_to_route_graph(
    sim_all: np.ndarray,
    n_proto: int,
    proto_labels_np: np.ndarray,
    sample_records: Sequence[Mapping[str, Any]],
    reranker: Optional[LocalFeatureReranker],
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]],
    rerank_topk: int,
    rerank_topid: int,
    rerank_alpha_ss: float,
    rerank_alpha_id: float,
    identity_local_agg: str,
    identity_local_topk: int,
    rerank_id_margin_low: float,
    rerank_id_margin_high: float,
    rerank_id_top1_low_scale: float,
    rerank_id_top1_high_boost: float,
    rerank_id_non_top1_scale: float,
) -> Tuple[np.ndarray, Optional[Any]]:
    return _maybe_fuse_unified_similarity(
        sim_all,
        sample_records=sample_records,
        proto_labels=proto_labels_np if n_proto > 0 else np.zeros((0,), dtype=int),
        exemplar_bank=exemplar_bank if n_proto > 0 else None,
        reranker=reranker,
        rerank_topk=rerank_topk,
        rerank_topid=rerank_topid,
        rerank_alpha_ss=rerank_alpha_ss,
        rerank_alpha_id=rerank_alpha_id if n_proto > 0 else 0.0,
        identity_local_agg=identity_local_agg,
        identity_local_topk=identity_local_topk,
        rerank_id_margin_low=rerank_id_margin_low,
        rerank_id_margin_high=rerank_id_margin_high,
        rerank_id_top1_low_scale=rerank_id_top1_low_scale,
        rerank_id_top1_high_boost=rerank_id_top1_high_boost,
        rerank_id_non_top1_scale=rerank_id_non_top1_scale,
    )


def _apply_sample_k_reciprocal_to_graph(
    sim_all: np.ndarray,
    n_proto: int,
    k1: int,
    k2: int,
    lambda_value: float,
) -> Tuple[np.ndarray, np.ndarray]:
    sim_all = np.asarray(sim_all, dtype=np.float32).copy()
    sample_sim = sim_all[n_proto:, n_proto:] if n_proto > 0 else sim_all
    reranked_sample_sim = k_reciprocal_rerank_similarity(
        sample_sim,
        k1=k1,
        k2=k2,
        lambda_value=lambda_value,
    )
    if n_proto > 0:
        sim_all[n_proto:, n_proto:] = reranked_sample_sim
    else:
        sim_all = reranked_sample_sim
    return sim_all, reranked_sample_sim


def _cluster_route_graph(
    sim_all: np.ndarray,
    n_proto: int,
    anchor_ids: np.ndarray,
    eps: float,
    cluster_backend: str,
    discovery_cluster_backend: str,
    discovery_mutual_topk: int,
    discovery_min_sim: float,
    rescue_max_cluster_size: int,
    rescue_proto_threshold: float,
    rescue_proto_margin: float,
    rescue_consistency: float,
    prototype_first_route: bool,
    prototype_first_threshold: float,
    prototype_first_margin: float,
    confidence_graph: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    route_debug: Dict[str, Any] = {}
    if str(cluster_backend) == 'confidence_graph' and confidence_graph is not None:
        cluster_labels_all, graph_stats = cluster_confidence_graph(
            graph_payload=confidence_graph,
            threshold=eps_to_similarity_threshold(eps),
            n_proto=n_proto,
            anchor_ids=anchor_ids,
        )
        route_debug.update(graph_stats)
        sample_cluster_labels = cluster_labels_all[n_proto:] if n_proto > 0 else cluster_labels_all
        rescue_stats: Dict[str, Any] = {}
        if n_proto > 0:
            sample_cluster_labels, cluster_labels_all, rescue_stats = _apply_small_cluster_rescue(
                sample_cluster_labels=sample_cluster_labels,
                cluster_labels_all=cluster_labels_all,
                sample_proto_scores=sim_all[n_proto:, :n_proto],
                anchor_labels_for_union=anchor_ids,
                n_proto=n_proto,
                max_cluster_size=int(rescue_max_cluster_size),
                proto_threshold=float(rescue_proto_threshold),
                proto_margin=float(rescue_proto_margin),
                consistency_threshold=float(rescue_consistency),
            )
        return sample_cluster_labels, cluster_labels_all, route_debug, rescue_stats
    if n_proto <= 0:
        sample_cluster_labels, discovery_stats = _cluster_pure_discovery_graph(
            sample_similarity=sim_all,
            threshold=eps_to_similarity_threshold(eps),
            backend=str(discovery_cluster_backend),
            mutual_topk=int(discovery_mutual_topk),
            min_sim=float(discovery_min_sim),
        )
        cluster_labels_all = sample_cluster_labels
        route_debug.update(discovery_stats)
    elif bool(prototype_first_route):
        sample_cluster_labels, cluster_labels_all, route_debug = _prototype_first_cluster(
            sim_all=sim_all,
            n_proto=n_proto,
            threshold=eps_to_similarity_threshold(eps),
            anchor_ids=anchor_ids,
            attach_threshold=float(prototype_first_threshold),
            attach_margin=float(prototype_first_margin),
        )
    else:
        cluster_labels_all = run_constrained_hclust(
            sim_all,
            threshold=eps_to_similarity_threshold(eps),
            anchor_ids=anchor_ids,
        )
        sample_cluster_labels = cluster_labels_all[n_proto:]

    rescue_stats: Dict[str, Any] = {}
    if n_proto > 0:
        sample_cluster_labels, cluster_labels_all, rescue_stats = _apply_small_cluster_rescue(
            sample_cluster_labels=sample_cluster_labels,
            cluster_labels_all=cluster_labels_all,
            sample_proto_scores=sim_all[n_proto:, :n_proto],
            anchor_labels_for_union=anchor_ids,
            n_proto=n_proto,
            max_cluster_size=int(rescue_max_cluster_size),
            proto_threshold=float(rescue_proto_threshold),
            proto_margin=float(rescue_proto_margin),
            consistency_threshold=float(rescue_consistency),
        )
    return sample_cluster_labels, cluster_labels_all, route_debug, rescue_stats


def _score_test_time_structure(
    metrics: Mapping[str, Any],
    stability: float,
    neighbor_consistency: float,
    route_name: str,
    dataset_name: str = '',
) -> float:
    sample_count = max(1.0, float(metrics.get('anchor_attached_count', 0)) + float(metrics.get('discovery_count', 0)))
    cluster_count_ratio = float(metrics.get('cluster_count', 0)) / sample_count
    singleton_ratio = float(metrics.get('singleton_ratio', 1.0))
    largest_cluster_ratio = float(metrics.get('largest_cluster_ratio', 1.0))
    singleton_penalty = max(0.0, singleton_ratio - 0.58)
    largest_penalty = max(0.0, largest_cluster_ratio - 0.20)
    cluster_count_penalty = max(0.0, cluster_count_ratio - 0.72)
    stability_term = 0.0 if np.isnan(stability) else float(stability)
    consistency_term = 0.0 if np.isnan(neighbor_consistency) else float(neighbor_consistency)
    anchor_attach_ratio = float(metrics.get('anchor_attached_ratio', 0.0))
    anchor_sink_ratio = float(metrics.get('anchor_receiver_max_ratio', 0.0))
    hybrid_attach_penalty = 0.0
    hybrid_sink_penalty = 0.0
    pure_fragment_penalty = 0.0
    hard_structure_penalty = 0.0
    if str(route_name) == 'hybrid':
        if str(dataset_name) == 'LynxID2025':
            hybrid_attach_penalty = max(0.0, anchor_attach_ratio - 0.72)
            hybrid_sink_penalty = 0.70 * max(0.0, anchor_sink_ratio - 0.36)
        else:
            hybrid_attach_penalty = max(0.0, anchor_attach_ratio - 0.65)
            hybrid_sink_penalty = max(0.0, anchor_sink_ratio - 0.30)
    else:
        pure_fragment_penalty = 1.55 * singleton_penalty + 0.55 * cluster_count_penalty
    if singleton_ratio >= 0.84:
        hard_structure_penalty += 2.50 + 3.0 * max(0.0, singleton_ratio - 0.84)
    if largest_cluster_ratio >= 0.16:
        hard_structure_penalty += 1.75 + 4.0 * max(0.0, largest_cluster_ratio - 0.16)
    sink_hard_threshold = 0.40 if str(dataset_name) == 'LynxID2025' else 0.30
    if anchor_sink_ratio >= sink_hard_threshold:
        hard_structure_penalty += 2.00 + 4.0 * max(0.0, anchor_sink_ratio - sink_hard_threshold)
    return (
        1.25 * stability_term
        + 0.35 * consistency_term
        - 0.85 * singleton_penalty
        - 1.25 * largest_penalty
        - pure_fragment_penalty
        - 0.85 * hybrid_attach_penalty
        - 1.15 * hybrid_sink_penalty
        - hard_structure_penalty
    )


def _build_test_route_cache(
    feats_qe: np.ndarray,
    test_records: Sequence[Mapping[str, Any]],
    route_name: str,
    prototype_memory: Optional[PrototypeMemory],
    reranker: Optional[LocalFeatureReranker],
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]],
    args,
    alpha_ss: float,
    alpha_id: float,
) -> Dict[str, Any]:
    route_proto = prototype_memory if route_name == 'hybrid' else None
    sim_all, n_proto, anchor_ids, proto_labels_np = _build_route_similarity_graph(
        sample_features_qe=feats_qe,
        prototype_memory=route_proto,
    )
    sim_all, post_kr_sample_sim = _apply_sample_k_reciprocal_to_graph(
        sim_all=sim_all,
        n_proto=n_proto,
        k1=int(args.kr_k1),
        k2=int(args.kr_k2),
        lambda_value=float(args.kr_lambda),
    )
    pre_local_sim_all = np.asarray(sim_all, dtype=np.float32).copy()
    sim_all, rerank_stats = _apply_local_fusion_to_route_graph(
        sim_all=sim_all,
        n_proto=n_proto,
        proto_labels_np=proto_labels_np,
        sample_records=test_records,
        reranker=reranker,
        exemplar_bank=exemplar_bank,
        rerank_topk=int(args.rerank_topk),
        rerank_topid=int(args.rerank_topid),
        rerank_alpha_ss=float(alpha_ss),
        rerank_alpha_id=float(alpha_id),
        identity_local_agg=str(args.identity_local_agg),
        identity_local_topk=int(args.identity_local_topk),
        rerank_id_margin_low=float(args.rerank_id_margin_low),
        rerank_id_margin_high=float(args.rerank_id_margin_high),
        rerank_id_top1_low_scale=float(args.rerank_id_top1_low_scale),
        rerank_id_top1_high_boost=float(args.rerank_id_top1_high_boost),
        rerank_id_non_top1_scale=float(args.rerank_id_non_top1_scale),
    )
    confidence_graph = build_confidence_graph(
        pre_local_sim_all=pre_local_sim_all,
        fused_sim_all=sim_all,
        n_proto=n_proto,
        anchor_ids=anchor_ids,
        rerank_stats=rerank_stats,
        args=args,
        route_name=str(route_name),
    )
    return {
        'sim_all': sim_all,
        'pre_local_sim_all': pre_local_sim_all,
        'n_proto': n_proto,
        'anchor_ids': anchor_ids,
        'proto_labels_np': proto_labels_np,
        'post_kr_sample_sim': post_kr_sample_sim,
        'final_sample_sim': sim_all[n_proto:, n_proto:] if n_proto > 0 else sim_all,
        'rerank_stats': rerank_stats,
        'confidence_graph': confidence_graph,
        'route': route_name,
        'rerank_alpha_ss': float(alpha_ss),
        'rerank_alpha_id': float(alpha_id),
        'test_records': list(test_records),
    }


def select_test_time_route_params(
    encoder: nn.Module,
    dataset_full,
    dataset_name: str,
    transform: T.Compose,
    args,
    prototype_memory: Optional[PrototypeMemory],
    reranker: Optional[LocalFeatureReranker],
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]],
    fallback_eps: float,
    fallback_k: int,
) -> Dict[str, Any]:
    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    if len(test_ds) == 0:
        return {
            'route': 'pure',
            'eps': float(fallback_eps),
            'qe_k': int(fallback_k),
            'rerank_alpha_ss': float(args.rerank_alpha_ss),
            'score': float('nan'),
            'debug': {},
            'cache': None,
        }

    loader = make_loader(
        test_ds,
        transform,
        args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers),
        prefetch_factor=int(args.prefetch_factor),
    )
    raw_feats = extract_embeddings(encoder, loader, args.device)
    test_records = _metadata_to_records(test_ds.metadata)
    qe_k_candidates = [int(x) for x in str(args.qe_k_candidates).split(',') if x.strip()]
    qe_k_candidates = _candidate_qe_k_values_for_dataset(str(dataset_name), qe_k_candidates, int(fallback_k))
    alpha_ss_candidates = _candidate_alpha_ss_values_for_dataset(str(dataset_name), float(args.rerank_alpha_ss))
    alpha_id_candidates = _candidate_alpha_id_values_for_dataset(str(dataset_name), float(args.rerank_alpha_id))
    if str(dataset_name) == 'TexasHornedLizards':
        route_candidates = ['pure']
    elif str(dataset_name) == 'LynxID2025':
        route_candidates = ['hybrid']
    else:
        route_candidates = ['pure', 'hybrid']
    cluster_backend_candidates = ['legacy']
    if bool(getattr(args, 'graph_cluster_enable', False)):
        cluster_backend_candidates.append('confidence_graph')
    backend_candidates = [str(args.discovery_cluster_backend)] if str(dataset_name) == 'LynxID2025' else [str(args.discovery_cluster_backend)]
    if str(dataset_name) not in {'TexasHornedLizards', 'LynxID2025'}:
        alternate_backend = 'single_link' if str(args.discovery_cluster_backend) == 'average_link' else 'average_link'
        if alternate_backend not in backend_candidates:
            backend_candidates.append(alternate_backend)
    best_result: Optional[Dict[str, Any]] = None
    selector_config = _effective_runtime_config(
        route='selector',
        discovery_cluster_backend=str(args.discovery_cluster_backend),
        discovery_mutual_topk=int(args.discovery_mutual_topk),
        rerank_alpha_ss=float(args.rerank_alpha_ss),
        rerank_alpha_id=float(args.rerank_alpha_id),
    )
    _print_effective_runtime_config('SelectorBase', selector_config)

    for qe_k in qe_k_candidates:
        feats_qe = query_expansion(raw_feats, k=qe_k, alpha=args.qe_alpha)
        base_sample_sim = feats_qe.dot(feats_qe.T)
        kr_sample_sim = k_reciprocal_rerank_similarity(
            base_sample_sim,
            k1=int(args.kr_k1),
            k2=int(args.kr_k2),
            lambda_value=float(args.kr_lambda),
        )
        gmm_center = _estimate_gmm_similarity_center(
            kr_sample_sim,
            topk=max(int(args.test_structure_topk), int(args.kr_k2)),
        )
        eps_candidates = _candidate_eps_values_for_dataset(
            str(dataset_name),
            _derive_test_time_eps_candidates(gmm_center, fallback_eps=float(fallback_eps)),
            float(fallback_eps),
        )

        for route_name in route_candidates:
            for backend_name in backend_candidates:
                route_alpha_id_candidates = [0.0] if route_name == 'pure' else alpha_id_candidates
                for alpha_id in route_alpha_id_candidates:
                    active_alpha_id = 0.0 if route_name == 'pure' else float(alpha_id)
                    for alpha_ss in alpha_ss_candidates:
                        route_cache = _build_test_route_cache(
                            feats_qe=feats_qe,
                            test_records=test_records,
                            route_name=route_name,
                            prototype_memory=prototype_memory,
                            reranker=reranker,
                            exemplar_bank=exemplar_bank,
                            args=args,
                            alpha_ss=float(alpha_ss),
                            alpha_id=float(active_alpha_id),
                        )
                        sim_all = route_cache['sim_all']
                        n_proto = int(route_cache['n_proto'])
                        anchor_ids = np.asarray(route_cache['anchor_ids'], dtype=int)
                        proto_labels_np = np.asarray(route_cache['proto_labels_np'], dtype=int)
                        rerank_stats = route_cache['rerank_stats']
                        final_sample_sim = np.asarray(route_cache['final_sample_sim'], dtype=np.float32)
                        neighbor_consistency = _neighbor_consistency(
                            before_similarity=np.asarray(route_cache['post_kr_sample_sim'], dtype=np.float32),
                            after_similarity=final_sample_sim,
                            topk=int(args.test_structure_topk),
                        )
                        for cluster_backend in cluster_backend_candidates:
                            per_eps: List[Dict[str, Any]] = []
                            for eps in eps_candidates:
                                sample_cluster_labels, cluster_labels_all, route_debug, rescue_stats = _cluster_route_graph(
                                    sim_all=sim_all,
                                    n_proto=n_proto,
                                    anchor_ids=anchor_ids,
                                    eps=float(eps),
                                    cluster_backend=str(cluster_backend),
                                    discovery_cluster_backend=str(backend_name),
                                    discovery_mutual_topk=int(args.discovery_mutual_topk),
                                    discovery_min_sim=float(args.discovery_min_sim),
                                    rescue_max_cluster_size=int(args.rescue_max_cluster_size),
                                    rescue_proto_threshold=float(args.rescue_proto_threshold),
                                    rescue_proto_margin=float(args.rescue_proto_margin),
                                    rescue_consistency=float(args.rescue_consistency),
                                    prototype_first_route=bool(getattr(args, 'prototype_first_route', False)),
                                    prototype_first_threshold=float(getattr(args, 'prototype_first_threshold', 0.60)),
                                    prototype_first_margin=float(getattr(args, 'prototype_first_margin', 0.08)),
                                    confidence_graph=route_cache.get('confidence_graph'),
                                )
                                debug_metrics = _analyze_unified_prediction(
                                    sample_cluster_labels=sample_cluster_labels,
                                    cluster_labels_all=cluster_labels_all,
                                    n_proto=n_proto,
                                    anchor_labels_for_union=anchor_ids,
                                )
                                debug_metrics.update(route_debug)
                                debug_metrics.update(rescue_stats)
                                proto_scores = sim_all[n_proto:, :n_proto] if n_proto > 0 else np.zeros((sample_cluster_labels.shape[0], 0), dtype=np.float32)
                                debug_metrics.update(_summarize_proto_scores(proto_scores))
                                per_eps.append({
                                    'eps': float(eps),
                                    'sample_cluster_labels': sample_cluster_labels,
                                    'cluster_labels_all': cluster_labels_all,
                                    'metrics': debug_metrics,
                                    'rerank_stats': rerank_stats,
                                })

                            for idx, item in enumerate(per_eps):
                                neighbors = []
                                if idx > 0:
                                    neighbors.append(adjusted_rand_score(item['sample_cluster_labels'], per_eps[idx - 1]['sample_cluster_labels']))
                                if idx + 1 < len(per_eps):
                                    neighbors.append(adjusted_rand_score(item['sample_cluster_labels'], per_eps[idx + 1]['sample_cluster_labels']))
                                stability = float(np.mean(neighbors)) if neighbors else float('nan')
                                score = _score_test_time_structure(
                                    item['metrics'],
                                    stability=stability,
                                    neighbor_consistency=neighbor_consistency,
                                    route_name=route_name,
                                    dataset_name=str(dataset_name),
                                )
                                effective_cfg = _effective_runtime_config(
                                    route=route_name,
                                    discovery_cluster_backend=str(backend_name),
                                    discovery_mutual_topk=int(args.discovery_mutual_topk),
                                    rerank_alpha_ss=float(alpha_ss),
                                    rerank_alpha_id=float(active_alpha_id),
                                )
                                result = {
                                    'route': route_name,
                                    'eps': float(item['eps']),
                                    'qe_k': int(qe_k),
                                    'rerank_alpha_ss': float(alpha_ss),
                                    'rerank_alpha_id': float(active_alpha_id),
                                    'discovery_cluster_backend': str(backend_name),
                                    'cluster_backend': str(cluster_backend),
                                    'score': float(score),
                                    'cache': {
                                        **route_cache,
                                        'raw_feats': raw_feats,
                                        'qe_feats': feats_qe,
                                        'qe_k': int(qe_k),
                                    'gmm_similarity_center': gmm_center if gmm_center is not None else float('nan'),
                                    'candidate_eps': [float(x['eps']) for x in per_eps],
                                    'effective_discovery_cluster_backend': str(backend_name),
                                    'effective_discovery_mutual_topk': int(args.discovery_mutual_topk),
                                    'effective_cluster_backend': str(cluster_backend),
                                    'sample_cluster_labels': np.asarray(item['sample_cluster_labels'], dtype=np.int32),
                                    'cluster_labels_all': np.asarray(item['cluster_labels_all'], dtype=np.int32),
                                },
                                    'debug': {
                                        **item['metrics'],
                                        **effective_cfg,
                                        'cluster_backend': str(cluster_backend),
                                        'stability': stability,
                                        'neighbor_consistency': neighbor_consistency,
                                        'gmm_similarity_center': gmm_center if gmm_center is not None else float('nan'),
                                        'candidate_eps': [float(x['eps']) for x in per_eps],
                                        'route': route_name,
                                        'qe_k': int(qe_k),
                                        'rerank_alpha_ss': float(alpha_ss),
                                        'rerank_alpha_id': float(active_alpha_id),
                                        'ss_pairs': int(getattr(rerank_stats, 'sample_sample_pairs', 0)) if rerank_stats is not None else 0,
                                        'sid_pairs': int(getattr(rerank_stats, 'sample_identity_pairs', 0)) if rerank_stats is not None else 0,
                                        'cluster_count_ratio': float(item['metrics'].get('cluster_count', 0)) / max(
                                            1.0,
                                            float(item['metrics'].get('anchor_attached_count', 0)) + float(item['metrics'].get('discovery_count', 0)),
                                        ),
                                    },
                                }
                                _save_debug_json(
                                    args,
                                    dataset_name,
                                    'test_time_select.jsonl',
                                    result['debug'],
                                )
                                print(
                                    f'  TestTimeSelect -> route={route_name} | backend={backend_name} | graph={cluster_backend} | qe_k={qe_k} | '
                                    f'alpha_ss={alpha_ss:.2f} | alpha_id={active_alpha_id:.2f} | eps={item["eps"]:.3f} | '
                                    f'score={score:.4f} | stability={stability:.4f} | '
                                    f'singleton={float(item["metrics"].get("singleton_ratio", float("nan"))):.4f} | '
                                    f'largest_ratio={float(item["metrics"].get("largest_cluster_ratio", float("nan"))):.4f} | '
                                    f'sink_ratio={float(item["metrics"].get("anchor_receiver_max_ratio", float("nan"))):.4f} | '
                                    f'sid_pairs={int(getattr(rerank_stats, "sample_identity_pairs", 0)) if rerank_stats is not None else 0} | '
                                    f'neighbor_consistency={neighbor_consistency:.4f}'
                                )
                                if best_result is None or float(result['score']) > float(best_result['score']):
                                    best_result = result

    if best_result is None:
        return {
            'route': 'pure',
            'eps': float(fallback_eps),
            'qe_k': int(fallback_k),
            'rerank_alpha_ss': float(args.rerank_alpha_ss),
            'score': float('nan'),
            'debug': {},
            'cache': None,
        }
    best_cache = best_result.get('cache')
    if best_cache is not None:
        _save_debug_npz(
            args,
            dataset_name,
            'test_time_best_embeddings.npz',
            raw_feats=np.asarray(best_cache.get('raw_feats', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
            qe_feats=np.asarray(best_cache.get('qe_feats', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
        )
        qe_feats = np.asarray(best_cache.get('qe_feats', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32)
        pre_snap = _topk_similarity_snapshot(
            qe_feats.dot(qe_feats.T) if qe_feats.size > 0 else np.zeros((0, 0), dtype=np.float32),
            topk=int(args.test_structure_topk),
        )
        post_snap = _topk_similarity_snapshot(
            np.asarray(best_cache.get('final_sample_sim', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32),
            topk=int(args.test_structure_topk),
        )
        _save_debug_npz(
            args,
            dataset_name,
            'test_time_similarity_topk.npz',
            pre_indices=pre_snap['indices'],
            pre_scores=pre_snap['scores'],
            post_indices=post_snap['indices'],
            post_scores=post_snap['scores'],
        )
    return best_result


def _prototype_first_cluster(
    sim_all: np.ndarray,
    n_proto: int,
    threshold: float,
    anchor_ids: np.ndarray,
    attach_threshold: float,
    attach_margin: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if n_proto <= 0:
        cluster_labels_all = run_constrained_hclust(sim_all, threshold=threshold, anchor_ids=anchor_ids)
        return cluster_labels_all[n_proto:], cluster_labels_all, {
            'prototype_first_attached_count': 0,
            'prototype_first_attached_ratio': 0.0,
            'prototype_first_top1_p50': float('nan'),
            'prototype_first_margin_p50': float('nan'),
        }

    sample_proto = np.asarray(sim_all[n_proto:, :n_proto], dtype=np.float32)
    n_samples = int(sample_proto.shape[0])
    if n_samples == 0:
        return np.zeros((0,), dtype=int), np.arange(n_proto, dtype=int), {
            'prototype_first_attached_count': 0,
            'prototype_first_attached_ratio': 0.0,
            'prototype_first_top1_p50': float('nan'),
            'prototype_first_margin_p50': float('nan'),
        }

    valid_proto_mask = np.asarray(anchor_ids[:n_proto], dtype=int) >= 0
    if not np.any(valid_proto_mask):
        attached_mask = np.zeros((n_samples,), dtype=bool)
        top1 = np.full((n_samples,), -1.0, dtype=np.float32)
        top2 = np.full((n_samples,), -1.0, dtype=np.float32)
        best_idx = np.zeros((n_samples,), dtype=int)
    else:
        masked_proto = np.where(valid_proto_mask[None, :], sample_proto, -1e9)
        if int(np.sum(valid_proto_mask)) == 1:
            best_idx = np.argmax(masked_proto, axis=1).astype(int)
            top1 = masked_proto[np.arange(n_samples), best_idx].astype(np.float32)
            top2 = np.full((n_samples,), -1.0, dtype=np.float32)
        else:
            order = np.argsort(masked_proto, axis=1)
            best_idx = order[:, -1]
            top1 = masked_proto[np.arange(n_samples), best_idx].astype(np.float32)
            top2 = masked_proto[np.arange(n_samples), order[:, -2]].astype(np.float32)
        attached_mask = (top1 >= float(attach_threshold)) & ((top1 - top2) >= float(attach_margin))
    margins = (top1 - top2).astype(np.float32)

    sample_cluster_labels = -np.ones((n_samples,), dtype=int)
    sample_cluster_labels[attached_mask] = best_idx[attached_mask].astype(int)
    residual_idx = np.where(~attached_mask)[0]
    if residual_idx.size > 0:
        residual_sim = np.asarray(sim_all[n_proto + residual_idx][:, n_proto + residual_idx], dtype=np.float32)
        residual_clusters = run_constrained_hclust(residual_sim, threshold=threshold, anchor_ids=None).astype(int)
        residual_clusters = residual_clusters + int(n_proto)
        sample_cluster_labels[residual_idx] = residual_clusters

    cluster_labels_all = np.empty((n_proto + n_samples,), dtype=int)
    cluster_labels_all[:n_proto] = np.arange(n_proto, dtype=int)
    cluster_labels_all[n_proto:] = sample_cluster_labels
    debug = {
        'prototype_first_attached_count': int(np.sum(attached_mask)),
        'prototype_first_attached_ratio': float(np.mean(attached_mask)) if n_samples > 0 else 0.0,
        'prototype_first_top1_p50': _safe_percentile(top1, 50),
        'prototype_first_margin_p50': _safe_percentile(margins, 50),
    }
    return sample_cluster_labels, cluster_labels_all, debug


def tune_eps_from_validation(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    prototype_memory: Optional[PrototypeMemory],
    eps_values: Sequence[float],
    k_candidates: Sequence[int],
    device: str,
    alpha: float = 0.5,
    mask_ratio: float = 0.0,  # New: proportion of anchor IDs to mask for robust tuning
    reranker: Optional[LocalFeatureReranker] = None,
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    rerank_topk: int = 20,
    rerank_topid: int = 5,
    rerank_alpha_ss: float = 0.05,
    rerank_alpha_id: float = 0.20,
    identity_local_agg: str = 'top3_mean',
    identity_local_topk: int = 3,
    rerank_id_margin_low: float = 0.03,
    rerank_id_margin_high: float = 0.10,
    rerank_id_top1_low_scale: float = 0.50,
    rerank_id_top1_high_boost: float = 1.25,
    rerank_id_non_top1_scale: float = 0.0,
    rescue_max_cluster_size: int = 2,
    rescue_proto_threshold: float = 0.68,
    rescue_proto_margin: float = 0.12,
    rescue_consistency: float = 1.0,
    prototype_first_route: bool = False,
    prototype_first_threshold: float = 0.60,
    prototype_first_margin: float = 0.08,
    discovery_cluster_backend: str = 'average_link',
    discovery_mutual_topk: int = 0,
    discovery_min_sim: float = 0.0,
) -> Tuple[Optional[float], Optional[float], Optional[int], Optional[Dict[str, Any]]]:
    if val_loader is None:
        return None, None, None, None
    proto = torch.zeros((0, 0), dtype=torch.float32, device=device)
    proto_labels = torch.zeros((0,), dtype=torch.long, device=device)
    if prototype_memory is not None:
        proto, proto_labels = prototype_memory.normalized_prototypes()
        if proto.shape[0] == 0:
            prototype_memory = None

    encoder.eval()
    all_feats: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    with torch.inference_mode():
        for imgs, labels in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            emb = F.normalize(encoder(imgs), dim=1).cpu().numpy()
            all_feats.append(emb)
            all_labels.append(np.array(labels.cpu().numpy(), dtype=int))

    if not all_feats or not k_candidates:
        return None, None, None, None
    raw_feats = np.vstack(all_feats)
    val_labels = np.concatenate(all_labels)
    sample_records = _records_from_loader_dataset(val_loader.dataset)
    if sample_records and len(sample_records) != int(raw_feats.shape[0]):
        print(
            f'      [Tuning] Warning: sample_records={len(sample_records)} '
            f'!= val_samples={int(raw_feats.shape[0])}; disabling local fusion for validation tune.'
        )
        sample_records = []
    
    best_eps: Optional[float] = None
    best_k: Optional[int] = None
    best_score: float = -1.0
    best_debug: Optional[Dict[str, Any]] = None
    
    # Optional Anchor Masking: Simulating unknown IDs to avoid over-optimistic epsilon selection
    masked_id_set: set = set()
    proto_np = proto.detach().cpu().numpy()
    proto_labels_np = proto_labels.detach().cpu().numpy().astype(int)
    if prototype_memory is not None and mask_ratio > 0:
        unique_ids = np.unique(proto_labels_np)
        n_mask = int(len(unique_ids) * mask_ratio)
        if n_mask > 0:
            rng = np.random.RandomState(42)
            mask_ids = rng.choice(unique_ids, n_mask, replace=False)
            masked_id_set = set(int(x) for x in mask_ids.tolist())
            keep_mask = np.array([int(lbl) not in masked_id_set for lbl in proto_labels_np.tolist()], dtype=bool)
            proto_np = proto_np[keep_mask]
            proto_labels_np = proto_labels_np[keep_mask]
            print(f'      [Tuning] Dropping {int(np.sum(~keep_mask))}/{len(unique_ids)} prototype IDs to simulate discovery.')
    masked_sample_mask = np.zeros_like(val_labels, dtype=bool)
    if masked_id_set:
        masked_sample_mask = np.array([int(lbl) in masked_id_set for lbl in val_labels.tolist()], dtype=bool)

    # Traversal Suggestion: Outer loop k, inner loop eps for efficient similarity re-computation
    for k in k_candidates:
        feats_qe = query_expansion(raw_feats, k=k, alpha=alpha)
        if proto_np.shape[0] > 0:
            all_nodes = np.vstack([proto_np, feats_qe])
            sim = all_nodes.dot(all_nodes.T)
            anchor_ids = np.concatenate([
                proto_labels_np,
                -np.ones((feats_qe.shape[0],), dtype=int),
            ])
        else:
            sim = feats_qe.dot(feats_qe.T)
            anchor_ids = -np.ones((feats_qe.shape[0],), dtype=int)
        sim_eval_base, rerank_stats = _maybe_fuse_unified_similarity(
            sim,
            sample_records=sample_records,
            proto_labels=proto_labels_np,
            exemplar_bank=exemplar_bank,
            reranker=reranker,
            rerank_topk=rerank_topk,
            rerank_topid=rerank_topid,
            rerank_alpha_ss=rerank_alpha_ss,
            rerank_alpha_id=rerank_alpha_id,
            identity_local_agg=identity_local_agg,
            identity_local_topk=identity_local_topk,
            rerank_id_margin_low=rerank_id_margin_low,
            rerank_id_margin_high=rerank_id_margin_high,
            rerank_id_top1_low_scale=rerank_id_top1_low_scale,
            rerank_id_top1_high_boost=rerank_id_top1_high_boost,
            rerank_id_non_top1_scale=rerank_id_non_top1_scale,
        )
        for eps in eps_values:
            thr = eps_to_similarity_threshold(eps)
            route_debug: Dict[str, Any] = {}
            if proto_np.shape[0] <= 0:
                clusters, discovery_stats = _cluster_pure_discovery_graph(
                    sample_similarity=sim_eval_base,
                    threshold=thr,
                    backend=str(discovery_cluster_backend),
                    mutual_topk=int(discovery_mutual_topk),
                    min_sim=float(discovery_min_sim),
                )
                clusters_all = clusters
                route_debug.update(discovery_stats)
            elif bool(prototype_first_route):
                clusters, clusters_all, route_debug = _prototype_first_cluster(
                    sim_all=sim_eval_base,
                    n_proto=proto_np.shape[0],
                    threshold=thr,
                    anchor_ids=anchor_ids,
                    attach_threshold=float(prototype_first_threshold),
                    attach_margin=float(prototype_first_margin),
                )
            else:
                clusters_all = run_constrained_hclust(sim_eval_base, threshold=thr, anchor_ids=anchor_ids)
                clusters = clusters_all[proto_np.shape[0]:]
            rescue_stats: Dict[str, Any] = {}
            if proto_np.shape[0] > 0:
                clusters, clusters_all, rescue_stats = _apply_small_cluster_rescue(
                    sample_cluster_labels=clusters,
                    cluster_labels_all=clusters_all,
                    sample_proto_scores=sim_eval_base[proto_np.shape[0]:, :proto_np.shape[0]],
                    anchor_labels_for_union=anchor_ids,
                    n_proto=proto_np.shape[0],
                    max_cluster_size=int(rescue_max_cluster_size),
                    proto_threshold=float(rescue_proto_threshold),
                    proto_margin=float(rescue_proto_margin),
                    consistency_threshold=float(rescue_consistency),
                )
            n_clusters = len(np.unique(clusters))
            score = adjusted_rand_score(val_labels, clusters)
            debug_metrics = _analyze_unified_prediction(
                sample_cluster_labels=clusters,
                cluster_labels_all=clusters_all,
                n_proto=proto_np.shape[0],
                anchor_labels_for_union=anchor_ids,
                gt_labels=val_labels,
                masked_sample_mask=masked_sample_mask,
            )
            proto_scores = (
                sim_eval_base[proto_np.shape[0]:, :proto_np.shape[0]]
                if proto_np.shape[0] > 0
                else np.zeros((clusters.shape[0], 0), dtype=np.float32)
            )
            debug_metrics.update(_summarize_proto_scores(proto_scores))
            if rerank_stats is not None:
                debug_metrics['ss_pairs'] = int(getattr(rerank_stats, 'sample_sample_pairs', 0))
                debug_metrics['sid_pairs'] = int(getattr(rerank_stats, 'sample_identity_pairs', 0))
                debug_metrics['avg_local_calls'] = float(getattr(rerank_stats, 'avg_local_calls_per_sample', 0.0))
            debug_metrics.update(route_debug)
            debug_metrics.update(rescue_stats)
            if best_eps is None or score > best_score:
                best_eps = float(eps)
                best_k = int(k)
                best_score = score
                best_debug = {
                    'k': int(k),
                    'eps': float(eps),
                    'n_clusters': int(n_clusters),
                    'sample_sample_pairs': int(getattr(rerank_stats, 'sample_sample_pairs', 0)) if rerank_stats is not None else 0,
                    'sample_identity_pairs': int(getattr(rerank_stats, 'sample_identity_pairs', 0)) if rerank_stats is not None else 0,
                    'avg_local_calls_per_sample': float(getattr(rerank_stats, 'avg_local_calls_per_sample', 0.0)) if rerank_stats is not None else 0.0,
                    **debug_metrics,
                }
            print(
                f'      k={k:2d}, eps={eps:.3f} -> clusters={n_clusters:4d}, ARI={score:.6f}, '
                f'split={debug_metrics.get("split_rate", float("nan")):.4f}, '
                f'merge={debug_metrics.get("merge_rate", float("nan")):.4f}, '
                f'singleton={debug_metrics.get("singleton_ratio", float("nan")):.4f}, '
                f'anchor_attach={debug_metrics.get("anchor_attached_ratio", float("nan")):.4f}, '
                f'pref_attach={debug_metrics.get("prototype_first_attached_ratio", float("nan")):.4f}, '
                f'rescue={int(debug_metrics.get("rescue_attached_clusters", 0))}/{int(debug_metrics.get("rescue_candidate_clusters", 0))}, '
                f'sid_pairs={int(getattr(rerank_stats, "sample_identity_pairs", 0)) if rerank_stats is not None else 0}, '
                f'masked_anchor_attach={debug_metrics.get("masked_anchor_attach_rate", float("nan")):.4f}'
            )
        if best_eps is not None:
            print(f'   k={k:2d} -> best_ari={best_score:.6f} (at eps={best_eps:.3f})')
    if best_debug is not None:
        print(f'   UnifiedTuneDebug best -> k={int(best_debug["k"]):2d}, eps={float(best_debug["eps"]):.3f}, ARI={float(best_score):.6f}')
        for line in _format_unified_debug_block('Tune', best_debug):
            print(line)
        print(
            f'  Tune Masked -> subset_ari={float(best_debug.get("masked_subset_ari", float("nan"))):.4f} '
            f'| masked_anchor_attach={float(best_debug.get("masked_anchor_attach_rate", float("nan"))):.4f}'
        )

    return best_eps, best_score, best_k, best_debug


def tune_route_from_validation(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    prototype_memory: Optional[PrototypeMemory],
    eps_values: Sequence[float],
    k_candidates: Sequence[int],
    device: str,
    dataset_name: str,
    alpha: float = 0.5,
    **kwargs,
) -> Tuple[str, Optional[float], Optional[int], Optional[float], Optional[Dict[str, Any]]]:
    pure_eps, pure_score, pure_k, pure_debug = tune_eps_from_validation(
        encoder=encoder,
        val_loader=val_loader,
        prototype_memory=None,
        eps_values=eps_values,
        k_candidates=k_candidates,
        device=device,
        alpha=alpha,
        mask_ratio=0.0,
        **kwargs,
    )
    if str(dataset_name) == 'TexasHornedLizards':
        if pure_debug is not None:
            pure_debug = {'route': 'pure', **pure_debug}
        return 'pure', pure_eps, pure_k, pure_score, pure_debug

    hybrid_eps, hybrid_score, hybrid_k, hybrid_debug = tune_eps_from_validation(
        encoder=encoder,
        val_loader=val_loader,
        prototype_memory=prototype_memory,
        eps_values=eps_values,
        k_candidates=k_candidates,
        device=device,
        alpha=alpha,
        **kwargs,
    )
    pure_score_cmp = float('-inf') if pure_score is None else float(pure_score)
    hybrid_score_cmp = float('-inf') if hybrid_score is None else float(hybrid_score)
    if hybrid_score_cmp > pure_score_cmp:
        if hybrid_debug is not None:
            hybrid_debug = {'route': 'hybrid', **hybrid_debug}
        return 'hybrid', hybrid_eps, hybrid_k, hybrid_score, hybrid_debug
    if pure_debug is not None:
        pure_debug = {'route': 'pure', **pure_debug}
    return 'pure', pure_eps, pure_k, pure_score, pure_debug


def generate_test_clusters(
    encoder: nn.Module,
    dataset_full,
    dataset_name: str,
    transform: T.Compose,
    args,
    cluster_eps: float,
    k: int = 5,
    alpha: float = 0.5,
    prototype_memory: Optional[PrototypeMemory] = None,
    reranker: Optional[LocalFeatureReranker] = None,
    exemplar_bank: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    rerank_topk: int = 20,
    rerank_topid: int = 5,
    rerank_alpha_ss: float = 0.05,
    rerank_alpha_id: float = 0.20,
    identity_local_agg: str = 'top3_mean',
    identity_local_topk: int = 3,
    rerank_id_margin_low: float = 0.03,
    rerank_id_margin_high: float = 0.10,
    rerank_id_top1_low_scale: float = 0.50,
    rerank_id_top1_high_boost: float = 1.25,
    rerank_id_non_top1_scale: float = 0.0,
    rescue_max_cluster_size: int = 2,
    rescue_proto_threshold: float = 0.68,
    rescue_proto_margin: float = 0.12,
    rescue_consistency: float = 1.0,
    prototype_first_route: bool = False,
    prototype_first_threshold: float = 0.60,
    prototype_first_margin: float = 0.08,
    discovery_cluster_backend: str = 'average_link',
    discovery_mutual_topk: int = 0,
    discovery_min_sim: float = 0.0,
    cluster_backend: str = 'legacy',
    precomputed: Optional[Dict[str, Any]] = None,
) -> None:
    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    if len(test_ds) == 0:
        print(f'  No test samples for {dataset_name}, skipping test clustering')
        return

    if prototype_memory is None:
        print(f'  Pure discovery clustering for {dataset_name}.')
        active_rerank_alpha_id = 0.0
    else:
        print(f'  Unified prototype+discovery clustering for {dataset_name}.')
        active_rerank_alpha_id = float(rerank_alpha_id)
    effective_config = _effective_runtime_config(
        route='hybrid' if prototype_memory is not None else 'pure',
        discovery_cluster_backend=str(discovery_cluster_backend),
        discovery_mutual_topk=int(discovery_mutual_topk),
        rerank_alpha_ss=float(rerank_alpha_ss),
        rerank_alpha_id=float(active_rerank_alpha_id),
    )
    _print_effective_runtime_config('FinalInference', effective_config)

    # 1. Extract or reuse test features / graph cache
    test_records = _metadata_to_records(test_ds.metadata)
    if precomputed is not None:
        test_feats_raw = np.asarray(precomputed.get('raw_feats', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32)
        test_feats_qe = np.asarray(precomputed.get('qe_feats', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32)
        sim_all = np.asarray(precomputed.get('sim_all', np.zeros((0, 0), dtype=np.float32)), dtype=np.float32)
        n_proto = int(precomputed.get('n_proto', 0))
        anchor_ids = np.asarray(precomputed.get('anchor_ids', np.zeros((n_proto,), dtype=int)), dtype=int)
        proto_labels_np = np.asarray(precomputed.get('proto_labels_np', np.zeros((n_proto,), dtype=int)), dtype=int)
        post_kr_sample_sim = np.asarray(precomputed.get('post_kr_sample_sim', sim_all[n_proto:, n_proto:] if sim_all.size > 0 else np.zeros((0, 0), dtype=np.float32)), dtype=np.float32)
        rerank_stats = precomputed.get('rerank_stats')
        confidence_graph = precomputed.get('confidence_graph')
        cluster_backend = str(precomputed.get('effective_cluster_backend', cluster_backend))
        if not test_records and precomputed.get('test_records'):
            test_records = list(precomputed.get('test_records', []))
    else:
        loader = make_loader(
            test_ds,
            transform,
            args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            seed=args.seed,
            pin_memory=bool(args.pin_memory),
            persistent_workers=bool(args.persistent_workers),
            prefetch_factor=int(args.prefetch_factor),
        )
        test_feats_raw = extract_embeddings(encoder, loader, args.device)
        test_feats_qe = query_expansion(test_feats_raw, k=k, alpha=alpha)

        # 2. Pure or unified clustering, depending on route selection
        route_cache = _build_test_route_cache(
            feats_qe=test_feats_qe,
            test_records=test_records,
            route_name='hybrid' if prototype_memory is not None else 'pure',
            prototype_memory=prototype_memory,
            reranker=reranker,
            exemplar_bank=exemplar_bank,
            args=args,
            alpha_ss=float(rerank_alpha_ss),
            alpha_id=float(active_rerank_alpha_id),
        )
        sim_all = np.asarray(route_cache['sim_all'], dtype=np.float32)
        n_proto = int(route_cache['n_proto'])
        anchor_ids = np.asarray(route_cache['anchor_ids'], dtype=int)
        proto_labels_np = np.asarray(route_cache['proto_labels_np'], dtype=int)
        post_kr_sample_sim = np.asarray(route_cache['post_kr_sample_sim'], dtype=np.float32)
        rerank_stats = route_cache['rerank_stats']
        confidence_graph = route_cache.get('confidence_graph')
    route_debug: Dict[str, Any] = {}
    if str(cluster_backend) == 'confidence_graph' and confidence_graph is not None:
        cluster_labels_all, graph_stats = cluster_confidence_graph(
            graph_payload=confidence_graph,
            threshold=eps_to_similarity_threshold(cluster_eps),
            n_proto=n_proto,
            anchor_ids=anchor_ids,
        )
        sample_cluster_labels = cluster_labels_all[n_proto:] if n_proto > 0 else cluster_labels_all
        route_debug.update(graph_stats)
    elif n_proto <= 0:
        sample_cluster_labels, discovery_stats = _cluster_pure_discovery_graph(
            sample_similarity=sim_all,
            threshold=eps_to_similarity_threshold(cluster_eps),
            backend=str(discovery_cluster_backend),
            mutual_topk=int(discovery_mutual_topk),
            min_sim=float(discovery_min_sim),
        )
        cluster_labels_all = sample_cluster_labels
        route_debug.update(discovery_stats)
    elif bool(prototype_first_route):
        sample_cluster_labels, cluster_labels_all, route_debug = _prototype_first_cluster(
            sim_all=sim_all,
            n_proto=n_proto,
            threshold=eps_to_similarity_threshold(cluster_eps),
            anchor_ids=anchor_ids,
            attach_threshold=float(prototype_first_threshold),
            attach_margin=float(prototype_first_margin),
        )
    else:
        cluster_labels_all = run_constrained_hclust(
            sim_all,
            threshold=eps_to_similarity_threshold(cluster_eps),
            anchor_ids=anchor_ids,
        )
        sample_cluster_labels = cluster_labels_all[n_proto:]
    rescue_stats: Dict[str, Any] = {}
    if n_proto > 0:
        full_anchor_ids = np.concatenate([
            proto_labels_np,
            -np.ones((test_feats_qe.shape[0],), dtype=int),
        ])
        sample_cluster_labels, cluster_labels_all, rescue_stats = _apply_small_cluster_rescue(
            sample_cluster_labels=sample_cluster_labels,
            cluster_labels_all=cluster_labels_all,
            sample_proto_scores=sim_all[n_proto:, :n_proto],
            anchor_labels_for_union=full_anchor_ids,
            n_proto=n_proto,
            max_cluster_size=int(rescue_max_cluster_size),
            proto_threshold=float(rescue_proto_threshold),
            proto_margin=float(rescue_proto_margin),
            consistency_threshold=float(rescue_consistency),
        )

    # 3. Convert clustering result to submission labels
    final_labels = [None] * len(test_ds)
    cluster_to_submission_id: Dict[int, int] = {}
    next_new_id = int(np.max(proto_labels_np)) + 1 if n_proto > 0 else 0
    unique_sample_clusters = np.unique(sample_cluster_labels)

    for c in unique_sample_clusters:
        c_int = int(c)
        if n_proto > 0:
            anchor_members = np.where(cluster_labels_all[:n_proto] == c_int)[0]
            if anchor_members.size > 0:
                cluster_to_submission_id[c_int] = int(proto_labels_np[int(anchor_members[0])])
                continue
        cluster_to_submission_id[c_int] = next_new_id
        next_new_id += 1

    for i in range(len(test_ds)):
        cid = cluster_to_submission_id[int(sample_cluster_labels[i])]
        final_labels[i] = f'cluster_{dataset_name}_{cid}'

    debug_metrics = _analyze_unified_prediction(
        sample_cluster_labels=sample_cluster_labels,
        cluster_labels_all=cluster_labels_all,
        n_proto=n_proto,
        anchor_labels_for_union=np.concatenate([
            proto_labels_np,
            -np.ones((len(test_ds),), dtype=int),
        ]) if n_proto > 0 else np.zeros((0,), dtype=int),
    )
    debug_metrics.update(route_debug)
    debug_metrics.update(rescue_stats)
    proto_scores = sim_all[n_proto:, :n_proto] if n_proto > 0 else np.zeros((len(test_ds), 0), dtype=np.float32)
    debug_metrics.update(_summarize_proto_scores(proto_scores))
    pre_rerank_sample_sim = test_feats_qe.dot(test_feats_qe.T)
    neighbor_consistency = _neighbor_consistency(
        pre_rerank_sample_sim,
        post_kr_sample_sim,
        topk=int(args.test_structure_topk),
    )

    print(
        f'  Unified constrained clustering: {len(test_ds)} samples -> '
        f'{len(unique_sample_clusters)} clusters (eps={cluster_eps:.3f}, qe_k={k}, qe_alpha={alpha}, graph={cluster_backend})'
    )
    print(f'  V3 InferenceDebug -> samples={len(test_ds)} | eps={cluster_eps:.3f} | qe_k={k} | qe_alpha={alpha}')
    for line in _format_unified_debug_block('Infer', debug_metrics):
        print(line)
    print(
        f'  Infer Discovery -> backend={debug_metrics.get("discovery_backend", "single_link")} '
        f'| kept_pairs={int(debug_metrics.get("discovery_kept_pairs", 0))}'
    )
    print(
        f'  Infer GlobalRerank -> neighbor_consistency={neighbor_consistency:.4f} '
        f'| kr_k1={int(args.kr_k1)} | kr_k2={int(args.kr_k2)} | kr_lambda={float(args.kr_lambda):.2f}'
    )
    if rerank_stats is not None:
        print(
            f'  V3 LocalFusion: ss_pairs={int(getattr(rerank_stats, "sample_sample_pairs", 0))} '
            f'| sid_pairs={int(getattr(rerank_stats, "sample_identity_pairs", 0))} '
            f'| avg_local_calls={float(getattr(rerank_stats, "avg_local_calls_per_sample", 0.0)):.2f} '
            f'| alpha_ss={float(rerank_alpha_ss):.2f} '
            f'| alpha_id={float(active_rerank_alpha_id):.2f} '
            f'| sid_agg={str(identity_local_agg)} '
            f'| sid_topk={int(identity_local_topk)}'
        )
    _save_debug_json(
        args,
        dataset_name,
        'inference_debug.jsonl',
        {
            'route': 'hybrid' if prototype_memory is not None else 'pure',
            **effective_config,
            'cluster_backend': str(cluster_backend),
            'eps': float(cluster_eps),
            'qe_k': int(k),
            'qe_alpha': float(alpha),
            'rerank_alpha_ss': float(rerank_alpha_ss),
            'rerank_alpha_id': float(active_rerank_alpha_id),
            **debug_metrics,
            'neighbor_consistency': neighbor_consistency,
            'ss_pairs': int(getattr(rerank_stats, 'sample_sample_pairs', 0)) if rerank_stats is not None else 0,
            'sid_pairs': int(getattr(rerank_stats, 'sample_identity_pairs', 0)) if rerank_stats is not None else 0,
            'top_cluster_sizes': _format_top_counts(sample_cluster_labels, topk=5),
        },
    )
    _save_debug_npz(
        args,
        dataset_name,
        'inference_embeddings.npz',
        qe_feats=np.asarray(test_feats_qe, dtype=np.float32),
    )
    pre_snap = _topk_similarity_snapshot(pre_rerank_sample_sim, topk=int(args.test_structure_topk))
    post_snap = _topk_similarity_snapshot(post_kr_sample_sim, topk=int(args.test_structure_topk))
    _save_debug_npz(
        args,
        dataset_name,
        'inference_similarity_topk.npz',
        pre_indices=pre_snap['indices'],
        pre_scores=pre_snap['scores'],
        post_indices=post_snap['indices'],
        post_scores=post_snap['scores'],
    )

    if args.save_submission:
        df = pd.DataFrame({
            'image_id': test_ds.metadata['image_id'].values, 
            'cluster': final_labels
        })
        fn = os.path.join(args.out_dir, f'submission_{dataset_name}_unified_hclust.csv')
        df.to_csv(fn, index=False)
        print(f'   Saved submission to {fn}')
        _save_debug_clusters_csv(args, dataset_name, test_ds.metadata['image_id'].values, final_labels)


def run_dataset_training(args, dataset_name: str, input_size: int, lr_defaults: Sequence[float], eps_defaults: Sequence[float]) -> None:
    device = args.device if args.device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    args.device = device
    hf_endpoint = configure_hf_endpoint(getattr(args, 'hf_endpoint', None))
    seed_everything(int(args.seed))
    os.makedirs(args.out_dir, exist_ok=True)
    dataset_dir = os.path.join(args.out_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    args.dataset_dir = dataset_dir
    _ensure_debug_dir(args, dataset_name)

    use_scaled_backbone_lr = dataset_name in MEGADESCRIPTOR_DATASETS
    print(f'Training {dataset_name} with device {device}')
    print(f'Using Hugging Face endpoint: {hf_endpoint}')
    startup_config = _effective_runtime_config(
        route='startup',
        discovery_cluster_backend=str(getattr(args, 'discovery_cluster_backend', 'average_link')),
        discovery_mutual_topk=int(getattr(args, 'discovery_mutual_topk', 0)),
        rerank_alpha_ss=float(getattr(args, 'rerank_alpha_ss', 0.0)),
        rerank_alpha_id=float(getattr(args, 'rerank_alpha_id', 0.0)),
    )
    _print_effective_runtime_config('Startup', startup_config)
    _save_debug_json(args, dataset_name, 'runtime_config.jsonl', startup_config)
    print(
        f'Loader config: workers={int(args.num_workers)} '
        f'| pin_memory={bool(args.pin_memory)} '
        f'| persistent_workers={bool(args.persistent_workers and int(args.num_workers) > 0)} '
        f'| prefetch_factor={int(args.prefetch_factor) if int(args.num_workers) > 0 else 0}'
    )
    reranker = LocalFeatureReranker(
        root=args.root,
        device=device,
        backend=args.rerank_backend,
        image_size=int(args.rerank_image_size),
        min_matches=int(args.rerank_min_matches),
        disable_cache=bool(args.rerank_disable_cache),
        image_cache_size=int(args.rerank_image_cache_size),
    )
    if reranker.warning:
        print(f'  Local rerank info: {reranker.warning}')
    elif reranker.is_enabled():
        print(
            f'  Local rerank config: backend={args.rerank_backend} '
            f'| image_cache_size={int(args.rerank_image_cache_size)}'
        )
    dataset_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    train_split = dataset_full.get_subset(dataset_full.df['split'] == 'train')
    train_ds_all = train_split.get_subset(train_split.df['dataset'] == dataset_name)
    if len(train_ds_all) == 0:
        print(f'No training samples for {dataset_name}; aborting')
        return
    train_ds, val_known_ds, val_unknown_ds = split_train_val(
        train_ds_all,
        args.val_frac,
        seed=int(args.seed),
        val_known_k=int(getattr(args, 'val_known_k', 2)),
    )
    train_identity_encoder = IdentityLabelEncoder(train_ds.metadata['identity'].fillna('').astype(str).tolist())
    eval_identity_encoder = make_eval_identity_encoder(
        train_ds.metadata['identity'].fillna('').astype(str).tolist(),
        train_ds_all.metadata['identity'].fillna('').astype(str).tolist(),
    )

    lr_values = parse_float_list(args.lr_grid)
    if not lr_values:
        lr_values = [args.lr] if args.lr else []
    if not lr_values:
        lr_values = list(lr_defaults)

    eps_values = parse_float_list(args.eps_candidates)
    if not eps_values:
        eps_values = [float(v) for v in eps_defaults]
    eps_values = sorted(set(float(v) for v in eps_values))
    args.eps_candidates = ','.join(str(v) for v in eps_values)
    eval_eps_values = parse_float_list(str(getattr(args, 'eval_eps_values', '')))
    if eval_eps_values:
        eval_eps_triplet = sorted(set(float(v) for v in eval_eps_values))
    else:
        eval_eps_triplet = select_eval_eps_triplet(eps_values)
    eval_cluster_eps = eval_eps_triplet[len(eval_eps_triplet) // 2]
    print(f'  Eval eps triplet for model selection: {[round(x, 4) for x in eval_eps_triplet]}')
    qe_k_candidates = [int(x) for x in str(args.qe_k_candidates).split(',') if x.strip()]
    if not qe_k_candidates:
        qe_k_candidates = [0]
    eval_qe_k = int(getattr(args, 'eval_qe_k', qe_k_candidates[0]))

    encoder_input_size, preprocess_cfg = get_encoder_config_for_name(dataset_name)
    input_size = int(encoder_input_size)
    mean = preprocess_cfg.get('mean')
    std = preprocess_cfg.get('std')
    train_transform = build_transform(input_size, is_training=True, mean=mean, std=std)
    eval_transform = build_transform(input_size, is_training=False, mean=mean, std=std)
    val_known_loader = None
    val_unknown_loader = None
    val_all_loader = None
    val_known_torch = None
    val_unknown_torch = None
    if val_known_ds is not None and len(val_known_ds) > 0:
        val_known_ds.set_transform(None)
        val_known_torch = WildlifeTorchDataset(val_known_ds, transform=eval_transform, identity_encoder=eval_identity_encoder)
        val_known_loader = _make_eval_loader_from_torch_dataset(val_known_torch, args)
    if val_unknown_ds is not None and len(val_unknown_ds) > 0:
        val_unknown_ds.set_transform(None)
        val_unknown_torch = WildlifeTorchDataset(val_unknown_ds, transform=eval_transform, identity_encoder=eval_identity_encoder)
        val_unknown_loader = _make_eval_loader_from_torch_dataset(val_unknown_torch, args)
    if val_known_torch is not None and val_unknown_torch is not None:
        val_all_loader = _make_eval_loader_from_torch_dataset(ConcatDataset([val_known_torch, val_unknown_torch]), args)
    elif val_known_loader is not None:
        val_all_loader = val_known_loader
    elif val_unknown_loader is not None:
        val_all_loader = val_unknown_loader

    train_labels_for_proto = train_identity_encoder.encode_series(train_ds.metadata['identity'].fillna('').astype(str).tolist())
    active_train_labels = sorted(set(int(x) for x in train_labels_for_proto.tolist() if int(x) >= 0))

    num_classes = len(train_identity_encoder.label_to_identity)
    best_lr: Optional[float] = None
    best_state_overall: Optional[dict] = None
    best_proto_state_overall: Optional[dict] = None
    best_epoch_overall: Optional[int] = None
    best_score: float = float('-inf')

    for lr in lr_values:
        print(f'Running epoch grid for lr={lr:.1e}')
        K = args.k
        P = max(1, args.batch_size // K)
        train_loader = make_train_loader(
            train_ds,
            train_transform,
            p=P,
            k=K,
            num_workers=args.num_workers,
            identity_encoder=train_identity_encoder,
            seed=args.seed,
            pin_memory=bool(args.pin_memory),
            persistent_workers=bool(args.persistent_workers),
            prefetch_factor=int(args.prefetch_factor),
        )
        encoder, encoder_input_size, _ = create_encoder_for_name(
            dataset_name,
            embedding_dim=args.embedding_dim,
            device='cpu',
            gem_p=args.gem_p,
        )
        encoder.to(device)
        _ensure_lazy_projection(encoder, encoder_input_size, device)
        arcface_head = SubCenterArcFace(
            num_classes=num_classes,
            embedding_dim=args.embedding_dim,
            k=int(args.arcface_subcenters),
            margin=float(args.arcface_margin),
            scale=float(args.arcface_scale),
        ).to(device)
        backbone_module = _extract_backbone_module(encoder)
        backbone_frozen = False
        if backbone_module is not None:
            _set_requires_grad(backbone_module, False)
            backbone_frozen = True
        optimizer = torch.optim.Adam(
            list(filter(lambda p: p.requires_grad, encoder.parameters())) + list(arcface_head.parameters()),
            lr=lr,
            weight_decay=args.weight_decay,
        )
        scaler = _make_grad_scaler(device, bool(args.use_amp))
        prototype_memory = PrototypeMemory(
            active_labels=active_train_labels,
            embedding_dim=args.embedding_dim,
            momentum=args.ema_momentum,
            device=device,
        )
        exemplar_bank_eval: Optional[Dict[int, List[Dict[str, Any]]]] = None

        for epoch in range(1, args.epochs + 1):
            total_loss, total_arcface, n_batches = _train_arcface_epoch(
                encoder=encoder,
                arcface_head=arcface_head,
                prototype_memory=prototype_memory,
                train_loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=bool(args.use_amp),
                triplet_weight=float(getattr(args, 'triplet_weight', 0.0)),
                triplet_margin=float(getattr(args, 'triplet_margin', 0.2)),
            )
            if epoch % args.log_every == 0 or epoch == args.epochs:
                avg_loss = total_loss / max(1, n_batches)
                avg_arcface = total_arcface / max(1, n_batches)
                print(f'  lr={lr:.1e} epoch {epoch}/{args.epochs} loss={avg_loss:.4f} ArcFace={avg_arcface:.4f}')
                if epoch % max(1, int(getattr(args, 'debug_save_interval', 1))) == 0 or epoch == args.epochs:
                    _save_debug_json(
                        args,
                        dataset_name,
                        'train_metrics.jsonl',
                        {
                            'epoch': int(epoch),
                            'lr': float(lr),
                            'train_loss': float(avg_loss),
                            'arcface_loss': float(avg_arcface),
                            'phase': 'split_train',
                        },
                    )
                if (epoch % 5 == 0 or epoch == args.epochs):
                    refresh_exemplar = (
                        exemplar_bank_eval is None
                        or epoch == args.epochs
                        or epoch % max(1, int(getattr(args, 'eval_exemplar_refresh', 15))) == 0
                    )
                    if (
                        refresh_exemplar
                        and
                        reranker is not None
                        and reranker.is_enabled()
                        and float(args.rerank_alpha_id) > 0.0
                        and int(args.rerank_topid) > 0
                    ):
                        exemplar_bank_eval = build_identity_exemplar_bank(
                            encoder=encoder,
                            wl_dataset=train_ds,
                            transform=eval_transform,
                            identity_encoder=train_identity_encoder,
                            prototype_memory=prototype_memory,
                            device=device,
                            eval_batch_size=args.eval_batch_size,
                            num_workers=args.num_workers,
                            seed=int(args.seed),
                            max_representatives=int(args.exemplar_max_representatives),
                            pin_memory=bool(args.pin_memory),
                            persistent_workers=bool(args.persistent_workers),
                            prefetch_factor=int(args.prefetch_factor),
                        )
                    val_all_cache, val_known_cache = _extract_eval_caches(
                        encoder=encoder,
                        val_all_loader=val_all_loader,
                        val_known_loader=val_known_loader,
                        device=device,
                    )
                    val_gap, val_gap_per_eps = compute_unified_val_gap_multi(
                        encoder,
                        val_all_loader,
                        prototype_memory,
                        device,
                        cluster_eps_values=eval_eps_triplet,
                        qe_k=eval_qe_k,
                        qe_alpha=args.qe_alpha,
                        reranker=reranker,
                        exemplar_bank=exemplar_bank_eval,
                        rerank_topk=int(args.rerank_topk),
                        rerank_topid=int(args.rerank_topid),
                        rerank_alpha_ss=float(args.rerank_alpha_ss),
                        rerank_alpha_id=float(args.rerank_alpha_id),
                        identity_local_agg=str(args.identity_local_agg),
                        identity_local_topk=int(args.identity_local_topk),
                        rerank_id_margin_low=float(args.rerank_id_margin_low),
                        rerank_id_margin_high=float(args.rerank_id_margin_high),
                        rerank_id_top1_low_scale=float(args.rerank_id_top1_low_scale),
                        rerank_id_top1_high_boost=float(args.rerank_id_top1_high_boost),
                        rerank_id_non_top1_scale=float(args.rerank_id_non_top1_scale),
                        prototype_first_route=bool(getattr(args, 'prototype_first_route', False)),
                        prototype_first_threshold=float(getattr(args, 'prototype_first_threshold', 0.60)),
                        prototype_first_margin=float(getattr(args, 'prototype_first_margin', 0.08)),
                        cached_eval=val_all_cache,
                    )
                    proto_top1 = compute_proto_top1(
                        encoder,
                        val_known_loader,
                        prototype_memory,
                        device,
                        cached_eval=val_known_cache,
                    )
                    val_known_proto_nce = compute_val_known_proto_nce(
                        encoder,
                        val_known_loader,
                        prototype_memory,
                        device,
                        temperature=args.temperature,
                        cached_eval=val_known_cache,
                    )
                    if val_gap is not None:
                        score = 0.7 * float(val_gap) + 0.3 * float(proto_top1 if proto_top1 is not None else 0.0)
                        _save_debug_json(
                            args,
                            dataset_name,
                            'val_metrics.jsonl',
                            {
                                'epoch': int(epoch),
                                'lr': float(lr),
                                'val_gap': float(val_gap),
                                'proto_top1': float(proto_top1) if proto_top1 is not None else float('nan'),
                                'val_known_proto_nce': float(val_known_proto_nce) if val_known_proto_nce is not None else float('nan'),
                                'selection_score': float(score),
                                'eval_eps_set': [float(x) for x in eval_eps_triplet],
                                'per_eps': {str(k): float(v) for k, v in val_gap_per_eps.items()},
                                'eval_qe_k': int(eval_qe_k),
                                'phase': 'split_train',
                            },
                        )
                        print(
                            f'   ValGapMean@3eps(ARI): {val_gap:.4f} '
                            f'| protoTop1: {proto_top1 if proto_top1 is not None else float("nan"):.4f} '
                            f'| valKnown ProtoNCE: {val_known_proto_nce if val_known_proto_nce is not None else float("nan"):.4f} '
                            f'| eval_eps_set: {[round(x, 3) for x in eval_eps_triplet]} '
                            f'| per_eps: {[round(val_gap_per_eps.get(float(x), float("nan")), 4) for x in eval_eps_triplet]} '
                            f'| eval_qe_k: {eval_qe_k} '
                            f'| Epoch {epoch}'
                        )
                        if score > best_score:
                            best_score = score
                            best_lr = lr
                            best_epoch_overall = epoch
                            best_state_overall = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
                            best_proto_state_overall = prototype_memory.state_dict()
            BACKBONE_FREEZE_EPOCHS = args.backbone_freeze_epochs
            if backbone_frozen and epoch == BACKBONE_FREEZE_EPOCHS:
                backbone_lr = 0.0
                if backbone_module is not None:
                    _set_requires_grad(backbone_module, True)
                    backbone_lr = 0.2 * lr if use_scaled_backbone_lr else lr
                    optimizer.add_param_group({'params': backbone_module.parameters(), 'lr': backbone_lr, 'weight_decay': args.weight_decay})
                prefix = '  ' if use_scaled_backbone_lr else '  (default) '
                print(f'{prefix}Unfroze backbone after {BACKBONE_FREEZE_EPOCHS} epochs (backbone_lr={backbone_lr:.1e})')
                backbone_frozen = False
        encoder.cpu()
        del encoder
        del arcface_head
        del optimizer
        if scaler is not None:
            del scaler
        del prototype_memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if best_state_overall is None or best_proto_state_overall is None:
        print(f'No evaluation records found for {dataset_name}; skipping')
        return
    print('  Selection Strategy: score = 0.7 * val_gap + 0.3 * proto_top1')
    print(
        f'  Overall Best -> LR: {best_lr:.1e}, Epoch: {best_epoch_overall}, '
        f'Score: {best_score:.4f}'
    )
    
    best_model_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_best.pth')
    torch.save(best_state_overall, best_model_path)

    # Keep eps search only once at the end (after full-train), per unified clustering workflow.
    best_eps = float(eval_cluster_eps)
    best_k = int(eval_qe_k)
    print(f'  Deferred eps tuning to final stage (init eps={best_eps:.3f}, k={best_k})')

    # Full-train should not terminate immediately after backbone unfreeze, especially on
    # MegaDescriptor datasets where the best split checkpoint can occur at the freeze boundary.
    final_epochs = max(
        int(best_epoch_overall),
        int(getattr(args, 'final_min_epochs', 0)),
        int(args.backbone_freeze_epochs) + int(getattr(args, 'final_min_extra_after_unfreeze', 0)),
    )
    full_train_ds = train_ds_all
    full_identity_encoder = IdentityLabelEncoder(full_train_ds.metadata['identity'].fillna('').astype(str).tolist())
    K_final, P_final = args.k, max(1, args.batch_size // args.k)
    final_loader = make_train_loader(
        full_train_ds,
        train_transform,
        p=P_final,
        k=K_final,
        num_workers=args.num_workers,
        identity_encoder=full_identity_encoder,
        seed=args.seed,
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers),
        prefetch_factor=int(args.prefetch_factor),
    )
    final_encoder, final_encoder_input_size, _ = create_encoder_for_name(
        dataset_name,
        embedding_dim=args.embedding_dim,
        device='cpu',
        gem_p=args.gem_p,
    )
    final_encoder.to(device)
    _ensure_lazy_projection(final_encoder, final_encoder_input_size, device)
    final_arcface = SubCenterArcFace(
        num_classes=len(full_identity_encoder.label_to_identity),
        embedding_dim=args.embedding_dim,
        k=int(args.arcface_subcenters),
        margin=float(args.arcface_margin),
        scale=float(args.arcface_scale),
    ).to(device)
    
    final_backbone = _extract_backbone_module(final_encoder)
    final_backbone_frozen = False
    if final_backbone is not None:
        _set_requires_grad(final_backbone, False)
        final_backbone_frozen = True
        
    final_optimizer = torch.optim.Adam(
        list(filter(lambda p: p.requires_grad, final_encoder.parameters())) + list(final_arcface.parameters()),
        lr=best_lr if best_lr is not None else args.lr,
        weight_decay=args.weight_decay,
    )
    final_scaler = _make_grad_scaler(device, bool(args.use_amp))
    full_train_labels_for_proto = full_identity_encoder.encode_series(full_train_ds.metadata['identity'].fillna('').astype(str).tolist())
    full_active_train_labels = sorted(set(int(x) for x in full_train_labels_for_proto.tolist() if int(x) >= 0))
    prototype_memory_final = PrototypeMemory(
        active_labels=full_active_train_labels,
        embedding_dim=args.embedding_dim,
        momentum=args.ema_momentum,
        device=device,
    )
    print(
        f'  Re-training on full train set for {final_epochs} epochs with lr={best_lr:.1e} '
        f'(best_epoch={int(best_epoch_overall)}, final_min_epochs={int(getattr(args, "final_min_epochs", 0))}, '
        f'min_after_unfreeze={int(args.backbone_freeze_epochs) + int(getattr(args, "final_min_extra_after_unfreeze", 0))})'
    )
    for epoch in range(1, final_epochs + 1):
        total_loss, total_arcface, n_batches = _train_arcface_epoch(
            encoder=final_encoder,
            arcface_head=final_arcface,
            prototype_memory=prototype_memory_final,
            train_loader=final_loader,
            optimizer=final_optimizer,
            scaler=final_scaler,
            device=device,
            use_amp=bool(args.use_amp),
            triplet_weight=float(getattr(args, 'triplet_weight', 0.0)),
            triplet_margin=float(getattr(args, 'triplet_margin', 0.2)),
        )
        if epoch % args.log_every == 0 or epoch == final_epochs:
            avg_loss = total_loss / max(1, n_batches)
            avg_arcface = total_arcface / max(1, n_batches)
            print(f'  final lr={best_lr if best_lr is not None else args.lr:.1e} epoch {epoch}/{final_epochs} loss={avg_loss:.4f} ArcFace={avg_arcface:.4f}')
            if epoch % max(1, int(getattr(args, 'debug_save_interval', 1))) == 0 or epoch == final_epochs:
                _save_debug_json(
                    args,
                    dataset_name,
                    'train_metrics.jsonl',
                    {
                        'epoch': int(epoch),
                        'lr': float(best_lr if best_lr is not None else args.lr),
                        'train_loss': float(avg_loss),
                        'arcface_loss': float(avg_arcface),
                        'phase': 'full_train',
                    },
                )
        if final_backbone_frozen and epoch == BACKBONE_FREEZE_EPOCHS:
            final_backbone_lr = 0.0
            if final_backbone is not None:
                _set_requires_grad(final_backbone, True)
                f_lr = best_lr if best_lr is not None else args.lr
                final_backbone_lr = 0.2 * f_lr if use_scaled_backbone_lr else f_lr
                final_optimizer.add_param_group({
                    'params': final_backbone.parameters(), 
                    'lr': final_backbone_lr, 
                    'weight_decay': args.weight_decay
                })
            prefix = '  ' if use_scaled_backbone_lr else '  (default) '
            print(f'{prefix}Unfroze final backbone after {BACKBONE_FREEZE_EPOCHS} epochs (backbone_lr={final_backbone_lr:.1e})')
            final_backbone_frozen = False
    final_state_full = {k: v.cpu().clone() for k, v in final_encoder.state_dict().items()}
    final_proto_state = prototype_memory_final.state_dict()
    final_model_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_fulltrain.pth')
    torch.save(final_state_full, final_model_path)
    final_proto_path = os.path.join(dataset_dir, f'prototype_memory_{dataset_name}_fulltrain.pth')
    torch.save(final_proto_state, final_proto_path)
    print(f'  Saved full-train encoder -> {final_model_path}')
    print(f'  Saved full-train prototype memory -> {final_proto_path}')
    final_encoder.eval()
    exemplar_bank_full: Dict[int, List[Dict[str, Any]]] = {}
    if reranker.is_enabled() and float(args.rerank_alpha_id) > 0.0 and int(args.rerank_topid) > 0:
        exemplar_bank_full = build_identity_exemplar_bank(
            encoder=final_encoder,
            wl_dataset=full_train_ds,
            transform=eval_transform,
            identity_encoder=full_identity_encoder,
            prototype_memory=prototype_memory_final,
            device=device,
            eval_batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            seed=int(args.seed),
            max_representatives=int(args.exemplar_max_representatives),
            pin_memory=bool(args.pin_memory),
            persistent_workers=bool(args.persistent_workers),
            prefetch_factor=int(args.prefetch_factor),
        )
        print(
            f'  Built exemplar bank for local fusion: '
            f'{len(exemplar_bank_full)} identities, max_representatives={int(args.exemplar_max_representatives)} '
            f'| sid_agg={str(args.identity_local_agg)} '
            f'| sid_topk={int(args.identity_local_topk)}'
        )

    test_time_choice = select_test_time_route_params(
        encoder=final_encoder,
        dataset_full=dataset_full,
        dataset_name=dataset_name,
        transform=eval_transform,
        args=args,
        prototype_memory=prototype_memory_final,
        reranker=reranker,
        exemplar_bank=exemplar_bank_full,
        fallback_eps=float(best_eps),
        fallback_k=int(best_k if best_k is not None else eval_qe_k),
    )
    test_time_choice = maybe_apply_test_time_adaptation(
        encoder=final_encoder,
        dataset_full=dataset_full,
        dataset_name=dataset_name,
        transform=eval_transform,
        args=args,
        prototype_memory=prototype_memory_final,
        reranker=reranker,
        exemplar_bank=exemplar_bank_full,
        fallback_eps=float(best_eps),
        fallback_k=int(best_k if best_k is not None else eval_qe_k),
        base_choice=test_time_choice,
    )
    route_name = str(test_time_choice.get('route', 'pure'))
    best_eps = float(test_time_choice.get('eps', best_eps))
    best_k = int(test_time_choice.get('qe_k', best_k if best_k is not None else eval_qe_k))
    final_alpha_ss = float(test_time_choice.get('rerank_alpha_ss', args.rerank_alpha_ss))
    final_alpha_id = float(test_time_choice.get('rerank_alpha_id', args.rerank_alpha_id))
    final_backend = str(test_time_choice.get('discovery_cluster_backend', getattr(args, 'discovery_cluster_backend', 'average_link')))
    use_proto_for_final = bool(route_name == 'hybrid')
    best_tune_debug = test_time_choice.get('debug', {})
    final_route_cache = test_time_choice.get('cache')
    final_config = _effective_runtime_config(
        route=route_name,
        discovery_cluster_backend=final_backend,
        discovery_mutual_topk=int(getattr(args, 'discovery_mutual_topk', 0)),
        rerank_alpha_ss=float(final_alpha_ss),
        rerank_alpha_id=(float(final_alpha_id) if use_proto_for_final else 0.0),
    )
    _print_effective_runtime_config('FinalSelect', final_config)
    _save_debug_json(args, dataset_name, 'runtime_config.jsonl', final_config)
    print(
        f'  Final submission route={route_name} | eps={best_eps:.3f} | '
        f'qe_k={best_k if best_k is not None else 5} | alpha_ss={final_alpha_ss:.2f} | alpha_id={final_alpha_id:.2f} | '
        f'test_score={float(test_time_choice.get("score", float("nan"))):.4f}'
    )
    if best_tune_debug:
        for line in _format_unified_debug_block('TestSelect', best_tune_debug):
            print(line)
    generate_test_clusters(
        final_encoder,
        dataset_full,
        dataset_name,
        eval_transform,
        args,
        best_eps,
        k=best_k if best_k is not None else 5,
        alpha=args.qe_alpha,
        prototype_memory=prototype_memory_final if use_proto_for_final else None,
        reranker=reranker,
        exemplar_bank=exemplar_bank_full,
        rerank_topk=int(args.rerank_topk),
        rerank_topid=int(args.rerank_topid),
        rerank_alpha_ss=final_alpha_ss,
        rerank_alpha_id=float(final_alpha_id),
        identity_local_agg=str(args.identity_local_agg),
        identity_local_topk=int(args.identity_local_topk),
        rerank_id_margin_low=float(args.rerank_id_margin_low),
        rerank_id_margin_high=float(args.rerank_id_margin_high),
        rerank_id_top1_low_scale=float(args.rerank_id_top1_low_scale),
        rerank_id_top1_high_boost=float(args.rerank_id_top1_high_boost),
        rerank_id_non_top1_scale=float(args.rerank_id_non_top1_scale),
        rescue_max_cluster_size=int(args.rescue_max_cluster_size),
        rescue_proto_threshold=float(args.rescue_proto_threshold),
        rescue_proto_margin=float(args.rescue_proto_margin),
        rescue_consistency=float(args.rescue_consistency),
        prototype_first_route=bool(getattr(args, 'prototype_first_route', False)),
        prototype_first_threshold=float(getattr(args, 'prototype_first_threshold', 0.60)),
        prototype_first_margin=float(getattr(args, 'prototype_first_margin', 0.08)),
        discovery_cluster_backend=final_backend,
        discovery_mutual_topk=int(getattr(args, 'discovery_mutual_topk', 0)),
        discovery_min_sim=float(getattr(args, 'discovery_min_sim', 0.0)),
        precomputed=final_route_cache,
    )
    final_encoder.cpu()
    del final_encoder
    del final_arcface
    del prototype_memory_final
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
