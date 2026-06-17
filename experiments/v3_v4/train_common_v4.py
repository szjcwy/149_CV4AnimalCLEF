import gc
import os
import json
import shutil
import inspect
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import networkx as nx
import scipy.spatial.distance as ssd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.cluster.hierarchy import linkage, fcluster
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import functional as TF
from transformers import AutoImageProcessor, AutoModel
from wildlife_datasets.datasets import AnimalCLEF2026
try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional at runtime
    tqdm = None
try:
    import hdbscan
except Exception:  # pragma: no cover - optional dependency
    hdbscan = None

from local_rerank_v3 import LocalFeatureReranker, fuse_similarity_with_local_rerank
from train_common_v3_new import (
    batch_hard_triplet_loss,
    IdentityLabelEncoder,
    PrototypeMemory,
    _ensure_lazy_projection,
    _extract_backbone_module,
    _resolve_last_stage_modules,
    _metadata_to_records,
    _safe_percentile,
    _set_requires_grad,
    WildlifeTorchDataset,
    adjusted_rand_score,
    build_record_image_preprocess,
    build_transform,
    configure_hf_endpoint,
    create_encoder_for_name,
    eps_to_similarity_threshold,
    extract_embeddings,
    get_encoder_config_for_name,
    make_train_loader,
    parse_float_list,
    proto_nce_loss,
    query_expansion,
    run_constrained_hclust,
    seed_everything,
    select_eval_eps_triplet,
    supervised_contrastive_loss,
)

_ORIENTATION_CODEBOOK = {
    '': 0,
    'unknown': 0,
    'nan': 0,
    'none': 0,
    'top': 1,
    'right': 2,
    'left': 3,
    'bottom': 4,
    'front': 5,
    'back': 6,
}

_SECONDARY_BACKBONE_MODEL_IDS = {
    'none': '',
    'miewid_msv3': 'conservationxlabs/miewid-msv3',
}

_SECONDARY_BACKBONE_CACHE: Dict[Tuple[str, str], '_FrozenHFBackboneEncoder'] = {}
_TRAINABLE_FUSION_MODES = {'trainable_linear', 'trainable_mlp'}


def add_common_args(parser) -> None:
    parser.add_argument('--root', type=str, default='./animal-clef-2026')
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr-grid', type=str, default='')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--embedding-dim', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--proto-weight', type=float, default=1.0)
    parser.add_argument('--supcon-weight', type=float, default=0.2)
    parser.add_argument('--supcon-temperature', type=float, default=0.1)
    parser.add_argument('--triplet-weight', type=float, default=0.0)
    parser.add_argument('--triplet-margin', type=float, default=0.2)
    parser.add_argument('--k', type=int, default=2, help='k for PKSampler')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--eps-candidates', type=str, default='')
    parser.add_argument('--save-submission', action='store_true')
    parser.set_defaults(save_submission=True)
    parser.add_argument('--backbone-freeze-epochs', type=int, default=10)
    parser.add_argument(
        '--backbone-unfreeze-mode',
        type=str,
        default='full_backbone',
        choices=['head_only', 'last_stage', 'full_backbone'],
        help='How much of the backbone to unfreeze after the frozen warmup.',
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out-dir', type=str, default='./runs/v4')
    parser.add_argument('--log-every', type=int, default=5)
    parser.add_argument('--val-every', type=int, default=10)
    parser.add_argument('--val-frac', type=float, default=0.15)
    parser.add_argument('--val-cluster-cap-per-identity', type=int, default=32)
    parser.add_argument('--val-cluster-min-per-identity', type=int, default=12)
    parser.add_argument('--export-large-clusters', dest='export_large_clusters', action='store_true')
    parser.add_argument('--no-export-large-clusters', dest='export_large_clusters', action='store_false')
    parser.add_argument('--export-large-cluster-min-size', type=int, default=20)
    parser.add_argument('--export-large-cluster-topk', type=int, default=20)
    parser.add_argument('--export-large-cluster-copy-images', dest='export_large_cluster_copy_images', action='store_true')
    parser.add_argument('--no-export-large-cluster-copy-images', dest='export_large_cluster_copy_images', action='store_false')
    parser.add_argument('--ema-momentum', type=float, default=0.95)
    parser.add_argument('--qe-k-candidates', type=str, default='0,2')
    parser.add_argument('--qe-alpha', type=float, default=0.5)
    parser.add_argument('--gem-p', type=float, default=1.0)
    parser.add_argument(
        '--encoder-backbone',
        type=str,
        default='auto',
        choices=[
            'auto',
            'megadescriptor_l_384',
            'efficientnetv2_rw_s',
            'miewid_msv3_multibranch',
            'miewid_msv3_partaware',
            'miewid_msv3_flankpatch',
        ],
        help='Optional dataset-specific backbone override for the encoder factory.',
    )
    parser.add_argument('--canonicalize-orientation', dest='canonicalize_orientation', action='store_true')
    parser.add_argument('--no-canonicalize-orientation', dest='canonicalize_orientation', action='store_false')
    parser.add_argument('--preserve-aspect-ratio', dest='preserve_aspect_ratio', action='store_true')
    parser.add_argument('--no-preserve-aspect-ratio', dest='preserve_aspect_ratio', action='store_false')
    parser.add_argument('--salamander-multibranch', dest='salamander_multibranch', action='store_true')
    parser.add_argument('--no-salamander-multibranch', dest='salamander_multibranch', action='store_false')
    parser.add_argument('--salamander-aux-attention', dest='salamander_aux_attention', action='store_true')
    parser.add_argument('--no-salamander-aux-attention', dest='salamander_aux_attention', action='store_false')
    parser.add_argument('--salamander-aux-attention-weight', type=float, default=0.35)
    parser.add_argument('--salamander-stripe-parts', type=str, default='2,3,4')
    parser.add_argument('--salamander-pair-verifier', dest='salamander_pair_verifier', action='store_true')
    parser.add_argument('--no-salamander-pair-verifier', dest='salamander_pair_verifier', action='store_false')
    parser.add_argument('--salamander-pair-topk', type=int, default=12)
    parser.add_argument('--salamander-pair-image-size', type=int, default=96)
    parser.add_argument('--salamander-orientation-pair-sampling', dest='salamander_orientation_pair_sampling', action='store_true')
    parser.add_argument('--no-salamander-orientation-pair-sampling', dest='salamander_orientation_pair_sampling', action='store_false')
    parser.add_argument('--lynx-orientation-pair-sampling', dest='lynx_orientation_pair_sampling', action='store_true')
    parser.add_argument('--no-lynx-orientation-pair-sampling', dest='lynx_orientation_pair_sampling', action='store_false')
    parser.add_argument('--lynx-orientation-pair-sampling-mode', type=str, default='soft', choices=['soft', 'hard'])
    parser.add_argument('--lynx-patch-consistency-weight', type=float, default=0.0)
    parser.add_argument('--salamander-orientation-align-weight', type=float, default=0.0)
    parser.add_argument('--salamander-orientation-align-target', type=float, default=0.75)
    parser.add_argument('--aug-grayscale-prob', type=float, default=0.0)
    parser.add_argument('--aug-blur-prob', type=float, default=0.0)
    parser.add_argument('--aug-blur-kernel-size', type=int, default=5)
    parser.add_argument('--aug-downsample-prob', type=float, default=0.0)
    parser.add_argument('--aug-downsample-min-scale', type=float, default=0.5)
    parser.add_argument('--aug-jpeg-prob', type=float, default=0.0)
    parser.add_argument('--aug-jpeg-quality-min', type=int, default=35)
    parser.add_argument('--aug-jpeg-quality-max', type=int, default=85)
    parser.add_argument('--aug-hflip-prob', type=float, default=0.5)
    parser.add_argument('--aug-random-erasing-prob', type=float, default=0.5)
    parser.add_argument('--aug-random-rotation-degrees', type=float, default=15.0)
    parser.add_argument('--aug-train-crop-scale-min', type=float, default=0.9)
    parser.add_argument('--aug-train-crop-scale-max', type=float, default=1.0)
    parser.add_argument('--aug-color-jitter-brightness', type=float, default=0.2)
    parser.add_argument('--aug-color-jitter-contrast', type=float, default=0.2)
    parser.add_argument('--aug-color-jitter-saturation', type=float, default=0.2)
    parser.add_argument('--aug-color-jitter-hue', type=float, default=0.1)
    parser.add_argument('--rerank-backend', type=str, default='none', choices=['none', 'aliked_lightglue', 'lynx_patch_descriptor'])
    parser.add_argument('--rerank-topk', type=int, default=20)
    parser.add_argument('--rerank-alpha-ss', type=float, default=0.2)
    parser.add_argument('--rerank-min-matches', type=int, default=12)
    parser.add_argument('--local-gate-threshold', type=float, default=0.50)
    parser.add_argument('--rerank-image-size', type=int, default=512)
    parser.add_argument('--rerank-disable-cache', action='store_true')
    parser.add_argument('--residual-mutual-topk', type=int, default=25)
    parser.add_argument('--residual-min-sim', type=float, default=0.0)
    parser.add_argument('--graph-min-confidence', type=float, default=0.18)
    parser.add_argument('--edge-feature-normalization', type=str, default='robust_quantile', choices=['none', 'robust_quantile'])
    parser.add_argument('--edge-weight-global-strength', type=float, default=0.35)
    parser.add_argument('--edge-weight-global-margin', type=float, default=0.25)
    parser.add_argument('--edge-weight-reciprocal', type=float, default=0.20)
    parser.add_argument('--edge-weight-local', type=float, default=0.20)
    parser.add_argument('--learn-edge-scorer', dest='learn_edge_scorer', action='store_true')
    parser.add_argument('--no-learn-edge-scorer', dest='learn_edge_scorer', action='store_false')
    parser.add_argument('--edge-scorer-max-pairs', type=int, default=60000)
    parser.add_argument('--edge-scorer-min-positive-pairs', type=int, default=64)
    parser.add_argument('--edge-scorer-blend', type=float, default=0.50)
    parser.add_argument('--secondary-backbone', type=str, default='none', choices=['none', 'miewid_msv3'])
    parser.add_argument('--secondary-backbone-topk', type=int, default=20)
    parser.add_argument('--secondary-backbone-batch-size', type=int, default=16)
    parser.add_argument('--secondary-backbone-apply-preprocess', dest='secondary_backbone_apply_preprocess', action='store_true')
    parser.add_argument('--no-secondary-backbone-apply-preprocess', dest='secondary_backbone_apply_preprocess', action='store_false')
    parser.add_argument('--recip-only-threshold-bonus', type=float, default=0.06)
    parser.add_argument('--recip-no-local-threshold-bonus', type=float, default=0.0)
    parser.add_argument('--bridge-suppression-giant-ratio', type=float, default=0.0)
    parser.add_argument('--bridge-suppression-threshold-penalty', type=float, default=0.0)
    parser.add_argument('--bridge-suppression-overlap-max', type=float, default=0.22)
    parser.add_argument('--embedding-postprocess', type=str, default='none', choices=['none', 'center', 'pca', 'pca_whiten'])
    parser.add_argument('--embedding-postprocess-dim', type=int, default=0)
    parser.add_argument('--embedding-postprocess-reg', type=float, default=1e-4)
    parser.add_argument('--embedding-fusion-mode', type=str, default='none', choices=['none', 'concat', 'trainable_linear', 'trainable_mlp'])
    parser.add_argument('--embedding-fusion-weight', type=float, default=0.5)
    parser.add_argument('--embedding-fusion-train-epochs', type=int, default=40)
    parser.add_argument('--embedding-fusion-train-batch-size', type=int, default=256)
    parser.add_argument('--embedding-fusion-train-lr', type=float, default=5e-3)
    parser.add_argument('--embedding-fusion-train-weight-decay', type=float, default=1e-4)
    parser.add_argument('--embedding-fusion-hidden-dim', type=int, default=512)
    parser.add_argument('--embedding-fusion-dropout', type=float, default=0.0)
    parser.add_argument('--embedding-fusion-proto-weight', type=float, default=1.0)
    parser.add_argument('--embedding-fusion-supcon-weight', type=float, default=0.25)
    parser.add_argument('--eval-hflip-tta', dest='eval_hflip_tta', action='store_true')
    parser.add_argument('--no-eval-hflip-tta', dest='eval_hflip_tta', action='store_false')
    parser.add_argument('--hybrid-prototype-route', dest='hybrid_prototype_route', action='store_true')
    parser.add_argument('--no-hybrid-prototype-route', dest='hybrid_prototype_route', action='store_false')
    parser.add_argument('--hybrid-prototype-threshold', type=float, default=0.68)
    parser.add_argument('--hybrid-prototype-margin', type=float, default=0.08)
    parser.add_argument('--hybrid-prototype-rescue-threshold', type=float, default=0.72)
    parser.add_argument('--hybrid-prototype-rescue-margin', type=float, default=0.10)
    parser.add_argument('--hybrid-prototype-rescue-max-size', type=int, default=3)
    parser.add_argument('--cluster-merge-average-link', dest='cluster_merge_average_link', action='store_true')
    parser.add_argument('--no-cluster-merge-average-link', dest='cluster_merge_average_link', action='store_false')
    parser.add_argument('--small-cluster-rescue', dest='small_cluster_rescue', action='store_true')
    parser.add_argument('--no-small-cluster-rescue', dest='small_cluster_rescue', action='store_false')
    parser.add_argument('--small-cluster-rescue-max-size', type=int, default=1)
    parser.add_argument('--small-cluster-rescue-min-support-pairs', type=int, default=1)
    parser.add_argument('--small-cluster-rescue-topk-pairs', type=int, default=4)
    parser.add_argument('--small-cluster-rescue-threshold-delta', type=float, default=0.02)
    parser.add_argument('--small-cluster-rescue-target-max-size', type=int, default=0)
    parser.add_argument('--small-cluster-rescue-forbid-topk-largest', type=int, default=0)
    parser.add_argument('--small-cluster-rescue-margin', type=float, default=0.0)
    parser.add_argument('--small-cluster-rescue-conf-min', type=float, default=0.0)
    parser.add_argument('--small-cluster-rescue-min-distinct-target-members', type=int, default=1)
    parser.add_argument('--small-cluster-rescue-centroid-weight', type=float, default=0.0)
    parser.add_argument('--small-cluster-rescue-centroid-min-sim', type=float, default=0.0)
    parser.add_argument('--cluster-merge-max-size', type=int, default=24)
    parser.add_argument('--cluster-merge-min-support-pairs', type=int, default=2)
    parser.add_argument('--cluster-merge-topk-pairs', type=int, default=6)
    parser.add_argument('--cluster-merge-threshold-delta', type=float, default=0.03)
    parser.add_argument('--split-large-clusters', dest='split_large_clusters', action='store_true')
    parser.add_argument('--no-split-large-clusters', dest='split_large_clusters', action='store_false')
    parser.add_argument('--split-large-cluster-ratio', type=float, default=0.12)
    parser.add_argument('--split-large-cluster-min-size', type=int, default=64)
    parser.add_argument('--split-large-cluster-threshold-delta', type=float, default=0.04)
    parser.add_argument('--split-large-cluster-max-rounds', type=int, default=2)
    parser.add_argument('--split-large-cluster-backend', type=str, default='louvain', choices=['connected_components', 'hclust', 'average_link', 'louvain', 'leiden'])
    parser.add_argument('--v4-edge-debug-json', action='store_true')
    parser.add_argument('--log-val-edge-detail', dest='log_val_edge_detail', action='store_true')
    parser.add_argument('--no-log-val-edge-detail', dest='log_val_edge_detail', action='store_false')
    parser.add_argument('--discovery-cluster-backend', type=str, default='connected_components', choices=['connected_components', 'hclust', 'average_link', 'hdbscan', 'louvain', 'leiden'])
    parser.add_argument('--discovery-cluster-backend-grid', type=str, default='')
    parser.add_argument('--discovery-hdbscan-min-cluster-size', type=int, default=2)
    parser.add_argument('--discovery-hdbscan-min-samples', type=int, default=1)
    parser.add_argument('--discovery-max-largest-cluster-ratio', type=float, default=0.25)
    parser.add_argument('--discovery-max-giant-component-ratio', type=float, default=0.50)
    parser.add_argument('--discovery-warn-largest-cluster-ratio', type=float, default=0.15)
    parser.add_argument('--checkpoint-rerank-top-n', type=int, default=3)
    parser.add_argument('--full-train-retrain', dest='full_train_retrain', action='store_true')
    parser.add_argument('--no-full-train-retrain', dest='full_train_retrain', action='store_false')
    parser.add_argument('--final-min-epochs', type=int, default=0)
    parser.add_argument('--final-min-extra-after-unfreeze', type=int, default=5)
    parser.add_argument('--disable-tqdm', action='store_true')
    parser.set_defaults(
        export_large_clusters=True,
        export_large_cluster_copy_images=True,
        learn_edge_scorer=False,
        log_val_edge_detail=False,
        hybrid_prototype_route=False,
        cluster_merge_average_link=True,
        small_cluster_rescue=True,
        split_large_clusters=True,
        eval_hflip_tta=False,
        full_train_retrain=True,
        canonicalize_orientation=False,
        preserve_aspect_ratio=False,
        salamander_multibranch=False,
        salamander_aux_attention=False,
        salamander_pair_verifier=False,
        salamander_orientation_pair_sampling=False,
        lynx_orientation_pair_sampling=False,
        lynx_orientation_pair_sampling_mode='soft',
        secondary_backbone_apply_preprocess=False,
    )


def _unpack_train_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor, Optional[Mapping[str, Any]]]:
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            return batch[0], batch[1], None
        if len(batch) >= 3:
            return batch[0], batch[1], batch[2]
    raise ValueError('Unexpected train batch format')


def _select_backbone_unfreeze_modules(
    backbone: Optional[torch.nn.Module],
    mode: str,
) -> Tuple[List[torch.nn.Module], List[str]]:
    if backbone is None:
        return [], []
    mode_norm = str(mode or 'full_backbone').strip().lower()
    if mode_norm == 'head_only':
        return [], ['<head_only>']
    if mode_norm == 'last_stage':
        return _resolve_last_stage_modules(backbone)
    return [backbone], ['<full_backbone>']


def _add_backbone_unfreeze_param_group(
    optimizer: torch.optim.Optimizer,
    *,
    backbone: Optional[torch.nn.Module],
    mode: str,
    lr: float,
    weight_decay: float,
) -> List[str]:
    modules, module_names = _select_backbone_unfreeze_modules(backbone, mode)
    if not modules:
        return module_names
    existing_param_ids = {id(param) for group in optimizer.param_groups for param in group.get('params', [])}
    params_to_add: List[torch.nn.Parameter] = []
    seen_ids = set()
    for module in modules:
        _set_requires_grad(module, True)
        for param in module.parameters():
            param_id = id(param)
            if param_id in existing_param_ids or param_id in seen_ids:
                continue
            params_to_add.append(param)
            seen_ids.add(param_id)
    if params_to_add:
        optimizer.add_param_group({'params': params_to_add, 'lr': lr, 'weight_decay': weight_decay})
    return module_names


def _encode_orientation_value(value: Any) -> int:
    key = str(value or '').strip().lower()
    return int(_ORIENTATION_CODEBOOK.get(key, 0))


def _batch_orientation_codes(batch_meta: Optional[Mapping[str, Any]], device: torch.device | str) -> Optional[torch.Tensor]:
    if not isinstance(batch_meta, Mapping):
        return None
    orientations = batch_meta.get('orientation')
    if orientations is None:
        return None
    if isinstance(orientations, torch.Tensor):
        return orientations.to(device=device, dtype=torch.long)
    if isinstance(orientations, np.ndarray):
        values = orientations.tolist()
    elif isinstance(orientations, (list, tuple)):
        values = list(orientations)
    else:
        values = [orientations]
    return torch.as_tensor([_encode_orientation_value(v) for v in values], dtype=torch.long, device=device)


def salamander_cross_orientation_alignment_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    orientation_codes: Optional[torch.Tensor],
    *,
    target_similarity: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    zero = features.sum() * 0.0
    stats = {'pair_count': 0.0, 'pair_mean_sim': float('nan')}
    if orientation_codes is None or features.ndim != 2 or labels.ndim != 1:
        return zero, stats
    if features.shape[0] <= 1 or orientation_codes.shape[0] != features.shape[0]:
        return zero, stats
    feats = F.normalize(features, dim=1)
    sim = torch.matmul(feats, feats.t())
    self_mask = torch.eye(features.shape[0], device=features.device, dtype=torch.bool)
    same_label = labels.view(-1, 1).eq(labels.view(1, -1))
    valid_orientation = orientation_codes.view(-1, 1).gt(0) & orientation_codes.view(1, -1).gt(0)
    diff_orientation = orientation_codes.view(-1, 1).ne(orientation_codes.view(1, -1))
    positive_mask = same_label & valid_orientation & diff_orientation & (~self_mask)
    pair_mask = torch.triu(positive_mask, diagonal=1)
    pair_count = int(pair_mask.sum().item())
    if pair_count <= 0:
        return zero, stats
    pair_sims = sim[pair_mask]
    loss = F.relu(float(target_similarity) - pair_sims).mean()
    stats['pair_count'] = float(pair_count)
    stats['pair_mean_sim'] = float(pair_sims.mean().detach().item())
    return loss, stats


def _get_encoder_aux_outputs(encoder: nn.Module) -> Dict[str, torch.Tensor]:
    getter = getattr(encoder, 'get_last_aux_outputs', None)
    if callable(getter):
        try:
            outputs = getter()
        except Exception:
            outputs = None
        if isinstance(outputs, Mapping):
            return {
                str(k): v
                for k, v in outputs.items()
                if torch.is_tensor(v)
            }
    return {}


def lynx_patch_consistency_loss(
    aux_outputs: Optional[Mapping[str, torch.Tensor]],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    stats = {'mean_cos': float('nan'), 'sample_count': 0.0}
    if not isinstance(aux_outputs, Mapping):
        raise RuntimeError('lynx_patch_consistency_loss expected mapping-like aux outputs')
    full_feat = aux_outputs.get('full_branch')
    patch_feat = aux_outputs.get('patch_branch')
    if not (torch.is_tensor(full_feat) and torch.is_tensor(patch_feat)):
        zero = None
        if torch.is_tensor(full_feat):
            zero = full_feat.sum() * 0.0
        elif torch.is_tensor(patch_feat):
            zero = patch_feat.sum() * 0.0
        if zero is None:
            raise RuntimeError('lynx_patch_consistency_loss requires at least one tensor branch')
        return zero, stats
    if full_feat.ndim != 2 or patch_feat.ndim != 2 or full_feat.shape != patch_feat.shape:
        zero = full_feat.sum() * 0.0
        return zero, stats
    if full_feat.shape[0] <= 0:
        zero = full_feat.sum() * 0.0
        return zero, stats
    full_norm = F.normalize(full_feat, dim=1)
    patch_norm = F.normalize(patch_feat, dim=1)
    pair_cos = torch.sum(full_norm * patch_norm, dim=1)
    loss = (1.0 - pair_cos).mean()
    stats['mean_cos'] = float(pair_cos.mean().detach().item())
    stats['sample_count'] = float(pair_cos.numel())
    return loss, stats


def _make_tqdm(*, total: Optional[int] = None, desc: str = '', enabled: bool = True):
    if not enabled or tqdm is None:
        return None
    return tqdm(total=total, desc=desc, leave=False, dynamic_ncols=True)


def _append_jsonl(path: str, record: Mapping[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(dict(record), ensure_ascii=False) + '\n')


def _append_text_log(path: str, line: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as fh:
        fh.write(str(line).rstrip() + '\n')


def _reset_text_log(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8'):
        pass


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    return str(value)


def _public_args_dict(args) -> Dict[str, Any]:
    return {
        str(k): _json_safe_value(v)
        for k, v in sorted(vars(args).items())
        if not str(k).startswith('_')
    }


def _initialize_run_output_dir(args) -> None:
    if bool(getattr(args, '_run_dir_initialized', False)):
        return
    base_out_dir = str(getattr(args, 'out_dir', './runs/v4'))
    os.makedirs(base_out_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(base_out_dir, timestamp)
    suffix = 1
    while os.path.exists(run_dir):
        run_dir = os.path.join(base_out_dir, f'{timestamp}_{suffix:02d}')
        suffix += 1
    os.makedirs(run_dir, exist_ok=True)
    setattr(args, '_base_out_dir', base_out_dir)
    setattr(args, '_run_timestamp', os.path.basename(run_dir))
    setattr(args, '_run_dir_initialized', True)
    args.out_dir = run_dir


def _v4_log_path(args, dataset_name: str) -> str:
    return os.path.join(str(getattr(args, 'out_dir', '.')), str(dataset_name), 'v4_debug.log')


def _write_v4_log(args, dataset_name: str, line: str) -> None:
    _append_text_log(_v4_log_path(args, dataset_name), line)


def _reset_v4_logs(args, dataset_name: str) -> None:
    _reset_text_log(_v4_log_path(args, dataset_name))
    if bool(getattr(args, 'v4_edge_debug_json', False)):
        debug_dir = os.path.join(str(getattr(args, 'out_dir', '.')), str(dataset_name))
        _reset_text_log(os.path.join(debug_dir, 'v4_edge_debug.jsonl'))


def _create_encoder_bundle(
    name: str,
    embedding_dim: int,
    device: str,
    gem_p: float,
    backbone_variant: str = 'auto',
    salamander_multibranch: bool = False,
    salamander_aux_attention: bool = False,
    salamander_aux_attention_weight: float = 0.35,
    salamander_stripe_parts: Optional[Sequence[int]] = None,
) -> Tuple[torch.nn.Module, int, Dict[str, Any]]:
    encoder_bundle = create_encoder_for_name(
        name,
        embedding_dim=embedding_dim,
        device=device,
        gem_p=gem_p,
        backbone_variant=backbone_variant,
        use_salamander_multibranch=bool(salamander_multibranch),
        use_salamander_aux_attention=bool(salamander_aux_attention),
        salamander_aux_attention_weight=float(salamander_aux_attention_weight),
        salamander_stripe_parts=salamander_stripe_parts,
    )
    if isinstance(encoder_bundle, tuple):
        if len(encoder_bundle) >= 2:
            preprocess = encoder_bundle[2] if len(encoder_bundle) >= 3 and isinstance(encoder_bundle[2], dict) else {}
            return encoder_bundle[0], int(encoder_bundle[1]), dict(preprocess)
    raise RuntimeError(f'Unexpected create_encoder_for_name return for {name!r}: {type(encoder_bundle)!r}')


def _build_runtime_transform(
    args,
    input_size: int,
    *,
    is_training: bool,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
):
    kwargs: Dict[str, Any] = {
        'is_training': is_training,
        'mean': mean,
        'std': std,
        'grayscale_prob': float(getattr(args, 'aug_grayscale_prob', 0.0)) if is_training else 0.0,
        'blur_prob': float(getattr(args, 'aug_blur_prob', 0.0)) if is_training else 0.0,
        'blur_kernel_size': int(getattr(args, 'aug_blur_kernel_size', 5)),
        'downsample_prob': float(getattr(args, 'aug_downsample_prob', 0.0)) if is_training else 0.0,
        'downsample_min_scale': float(getattr(args, 'aug_downsample_min_scale', 0.5)),
        'jpeg_prob': float(getattr(args, 'aug_jpeg_prob', 0.0)) if is_training else 0.0,
        'jpeg_quality_min': int(getattr(args, 'aug_jpeg_quality_min', 35)),
        'jpeg_quality_max': int(getattr(args, 'aug_jpeg_quality_max', 85)),
        'preserve_aspect_ratio': bool(getattr(args, 'preserve_aspect_ratio', False)),
        'hflip_prob': float(getattr(args, 'aug_hflip_prob', 0.5)) if is_training else 0.0,
        'random_erasing_prob': float(getattr(args, 'aug_random_erasing_prob', 0.5)) if is_training else 0.0,
        'random_rotation_degrees': float(getattr(args, 'aug_random_rotation_degrees', 15.0)) if is_training else 0.0,
        'train_crop_scale_min': float(getattr(args, 'aug_train_crop_scale_min', 0.9)),
        'train_crop_scale_max': float(getattr(args, 'aug_train_crop_scale_max', 1.0)),
        'color_jitter_brightness': float(getattr(args, 'aug_color_jitter_brightness', 0.2)) if is_training else 0.0,
        'color_jitter_contrast': float(getattr(args, 'aug_color_jitter_contrast', 0.2)) if is_training else 0.0,
        'color_jitter_saturation': float(getattr(args, 'aug_color_jitter_saturation', 0.2)) if is_training else 0.0,
        'color_jitter_hue': float(getattr(args, 'aug_color_jitter_hue', 0.1)) if is_training else 0.0,
    }
    try:
        supported = set(inspect.signature(build_transform).parameters.keys())
    except Exception:
        supported = set()
    if supported:
        kwargs = {k: v for k, v in kwargs.items() if k in supported}
    return build_transform(input_size, **kwargs)


def _top1_similarity_summary(features: np.ndarray) -> Tuple[float, float]:
    feats = np.asarray(features, dtype=np.float32)
    n = int(feats.shape[0])
    if n <= 1:
        return float('nan'), float('nan')
    sim = feats.dot(feats.T).astype(np.float32)
    np.fill_diagonal(sim, -np.inf)
    top1 = np.max(sim, axis=1)
    return _safe_percentile(top1, 50), _safe_percentile(top1, 90)


def _extract_dataset_embeddings_with_debug(
    encoder: torch.nn.Module,
    wl_dataset,
    transform,
    identity_encoder: IdentityLabelEncoder,
    image_preprocess,
    device: str,
    eval_batch_size: int,
    num_workers: int,
    seed: int,
    eval_hflip_tta: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[Mapping[str, Any]], Dict[str, float]]:
    torch_ds = WildlifeTorchDataset(
        wl_dataset,
        transform=transform,
        identity_encoder=identity_encoder,
        image_preprocess=image_preprocess,
    )
    loader = DataLoader(
        torch_ds,
        batch_size=int(eval_batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=True,
    )
    feats = extract_embeddings(encoder, loader, device).astype(np.float32)
    debug_stats: Dict[str, float] = {
        'eval_hflip_tta_enabled': 0.0,
        'hflip_feat_cos_p50': float('nan'),
        'hflip_feat_cos_p90': float('nan'),
        'hflip_top1_orig_p50': float('nan'),
        'hflip_top1_orig_p90': float('nan'),
        'hflip_top1_fused_p50': float('nan'),
        'hflip_top1_fused_p90': float('nan'),
        'hflip_top1_gain_p50': float('nan'),
        'hflip_top1_gain_p90': float('nan'),
    }
    if bool(eval_hflip_tta):
        def _flip_transform(img):
            img_t = transform(img) if transform is not None else img
            if not isinstance(img_t, torch.Tensor):
                raise RuntimeError('eval_hflip_tta expects transform to return a tensor')
            return torch.flip(img_t, dims=[2])

        flip_ds = WildlifeTorchDataset(
            wl_dataset,
            transform=_flip_transform,
            identity_encoder=identity_encoder,
            image_preprocess=image_preprocess,
        )
        flip_loader = DataLoader(
            flip_ds,
            batch_size=int(eval_batch_size),
            shuffle=False,
            num_workers=int(num_workers),
            pin_memory=True,
        )
        flip_feats = extract_embeddings(encoder, flip_loader, device).astype(np.float32)
        if flip_feats.shape == feats.shape and flip_feats.size > 0:
            orig_feats = np.asarray(feats, dtype=np.float32)
            feat_cos = np.sum(orig_feats * flip_feats, axis=1).astype(np.float32)
            feats = feats + flip_feats
            norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
            feats = (feats / norms).astype(np.float32)
            orig_top1_p50, orig_top1_p90 = _top1_similarity_summary(orig_feats)
            fused_top1_p50, fused_top1_p90 = _top1_similarity_summary(feats)
            if np.isfinite(orig_top1_p50) and np.isfinite(fused_top1_p50):
                gain_p50 = float(fused_top1_p50 - orig_top1_p50)
            else:
                gain_p50 = float('nan')
            if np.isfinite(orig_top1_p90) and np.isfinite(fused_top1_p90):
                gain_p90 = float(fused_top1_p90 - orig_top1_p90)
            else:
                gain_p90 = float('nan')
            debug_stats.update(
                {
                    'eval_hflip_tta_enabled': 1.0,
                    'hflip_feat_cos_p50': _safe_percentile(feat_cos, 50),
                    'hflip_feat_cos_p90': _safe_percentile(feat_cos, 90),
                    'hflip_top1_orig_p50': float(orig_top1_p50),
                    'hflip_top1_orig_p90': float(orig_top1_p90),
                    'hflip_top1_fused_p50': float(fused_top1_p50),
                    'hflip_top1_fused_p90': float(fused_top1_p90),
                    'hflip_top1_gain_p50': float(gain_p50),
                    'hflip_top1_gain_p90': float(gain_p90),
                }
            )
    labels = np.asarray(torch_ds.labels, dtype=int)
    records = list(torch_ds.records)
    return feats, labels, records, debug_stats


def extract_dataset_embeddings(
    encoder: torch.nn.Module,
    wl_dataset,
    transform,
    identity_encoder: IdentityLabelEncoder,
    image_preprocess,
    device: str,
    eval_batch_size: int,
    num_workers: int,
    seed: int,
    eval_hflip_tta: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[Mapping[str, Any]]]:
    feats, labels, records, _ = _extract_dataset_embeddings_with_debug(
        encoder=encoder,
        wl_dataset=wl_dataset,
        transform=transform,
        identity_encoder=identity_encoder,
        image_preprocess=image_preprocess,
        device=device,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        seed=seed,
        eval_hflip_tta=bool(eval_hflip_tta),
    )
    return feats, labels, records


def _mutual_topk_pairs_np(similarity: np.ndarray, topk: int) -> List[Tuple[int, int]]:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n <= 1 or topk <= 0:
        return []
    candidate_count = min(n, max(2, int(topk) + 1))
    order = np.argsort(sim, axis=1)[:, -candidate_count:]
    neighbors: List[set[int]] = []
    for i in range(n):
        row = [int(j) for j in order[i].tolist() if int(j) != i]
        if len(row) > int(topk):
            row = row[-int(topk):]
        neighbors.append(set(row))
    pairs: List[Tuple[int, int]] = []
    for i in range(n):
        for j in neighbors[i]:
            if j <= i:
                continue
            if i in neighbors[j]:
                pairs.append((i, j))
    return pairs


def _apply_mutual_knn_filter(similarity: np.ndarray, topk: int, min_sim: float) -> Tuple[np.ndarray, int]:
    sim = np.asarray(similarity, dtype=np.float32).copy()
    n = int(sim.shape[0])
    if n <= 1:
        return sim, 0
    kept_pairs = 0
    keep = np.eye(n, dtype=bool)
    if int(topk) > 0:
        for i, j in _mutual_topk_pairs_np(sim, topk=int(topk)):
            if float(sim[i, j]) >= float(min_sim):
                keep[i, j] = True
                keep[j, i] = True
                kept_pairs += 1
    elif float(min_sim) <= -1.0:
        keep = np.ones((n, n), dtype=bool)
    else:
        keep = sim >= float(min_sim)
        np.fill_diagonal(keep, True)
        kept_pairs = int(np.count_nonzero(np.triu(keep, k=1)))
    sim = np.where(keep, sim, -1.0)
    np.fill_diagonal(sim, 1.0)
    return sim, kept_pairs


def _candidate_topk_mask(similarity: np.ndarray, topk: int) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n <= 1 or int(topk) <= 0:
        return np.zeros((n, n), dtype=bool)
    candidate_count = min(n, max(2, int(topk) + 1))
    order = np.argsort(sim, axis=1)[:, -candidate_count:]
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        row = [int(j) for j in order[i].tolist() if int(j) != i]
        if len(row) > int(topk):
            row = row[-int(topk):]
        if row:
            mask[i, np.asarray(row, dtype=int)] = True
    mask = mask | mask.T
    np.fill_diagonal(mask, False)
    return mask


def _coerce_image_to_pil_rgb(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert('RGB')
    if isinstance(image, torch.Tensor):
        tensor = image.detach().cpu()
        if tensor.ndim == 3 and tensor.shape[0] in (1, 3):
            if tensor.shape[0] == 1:
                tensor = tensor.repeat(3, 1, 1)
            arr = tensor.permute(1, 2, 0).numpy()
            if arr.dtype != np.uint8:
                if float(np.nanmax(arr)) <= 1.0 + 1e-6 and float(np.nanmin(arr)) >= -1e-6:
                    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
            return Image.fromarray(arr, mode='RGB')
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise RuntimeError('Unsupported image type for Salamander pair verifier')
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if float(np.nanmax(arr)) <= 1.0 + 1e-6 and float(np.nanmin(arr)) >= -1e-6:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode='RGB')


class _FrozenHFBackboneEncoder:
    def __init__(self, model_name: str, device: str) -> None:
        self.model_name = str(model_name)
        self.device = str(device)
        self.processor = None
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        self.input_size = 512
        try:
            self.processor = AutoImageProcessor.from_pretrained(self.model_name, trust_remote_code=True)
        except Exception:
            self.processor = None
        self.model = AutoModel.from_pretrained(self.model_name, trust_remote_code=True).eval().to(self.device)
        if self.processor is not None:
            if hasattr(self.processor, 'image_mean') and hasattr(self.processor, 'image_std'):
                self.mean = tuple(float(x) for x in self.processor.image_mean)
                self.std = tuple(float(x) for x in self.processor.image_std)
            size = getattr(self.processor, 'size', None)
            if isinstance(size, dict):
                self.input_size = int(size.get('height') or size.get('width') or size.get('shortest_edge') or self.input_size)
            elif isinstance(size, (tuple, list)) and size:
                self.input_size = int(size[0])

    def encode_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        pil_images = [img.convert('RGB') for img in images]
        if not pil_images:
            return np.zeros((0, 0), dtype=np.float32)
        if self.processor is not None:
            inputs = self.processor(images=pil_images, return_tensors='pt')
            pixel_values = inputs['pixel_values'].to(self.device)
        else:
            tensors = []
            for img in pil_images:
                resized = img.resize((self.input_size, self.input_size), resample=Image.BILINEAR)
                x = TF.to_tensor(resized)
                tensors.append(TF.normalize(x, self.mean, self.std))
            pixel_values = torch.stack(tensors, dim=0).to(self.device)
        with torch.inference_mode():
            outputs = self.model(pixel_values)
        if isinstance(outputs, torch.Tensor):
            feat = outputs
        elif hasattr(outputs, 'pooler_output') and getattr(outputs, 'pooler_output') is not None:
            feat = outputs.pooler_output
        elif hasattr(outputs, 'last_hidden_state') and getattr(outputs, 'last_hidden_state') is not None:
            feat = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)) and len(outputs) > 0:
            feat = outputs[0]
        else:
            raise RuntimeError(f'Unexpected HF output from {self.model_name}')
        if feat.ndim == 3:
            feat = feat[:, 0]
        elif feat.ndim > 3:
            feat = feat.mean(dim=tuple(range(2, feat.ndim)))
        feat = F.normalize(feat, dim=1)
        return feat.detach().cpu().numpy().astype(np.float32)


def _resolve_secondary_backbone_model_name(backbone_variant: str) -> str:
    key = str(backbone_variant or 'none').strip().lower()
    return str(_SECONDARY_BACKBONE_MODEL_IDS.get(key, ''))


def _get_secondary_backbone_encoder(backbone_variant: str, device: str) -> Optional[_FrozenHFBackboneEncoder]:
    model_name = _resolve_secondary_backbone_model_name(backbone_variant)
    if not model_name:
        return None
    cache_key = (str(model_name), str(device))
    encoder = _SECONDARY_BACKBONE_CACHE.get(cache_key)
    if encoder is None:
        encoder = _FrozenHFBackboneEncoder(model_name, device=str(device))
        _SECONDARY_BACKBONE_CACHE[cache_key] = encoder
    return encoder


def _normalize_rows_np(feats: np.ndarray) -> np.ndarray:
    x = np.asarray(feats, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        return x.astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype(np.float32)


def _is_trainable_embedding_fusion_mode(mode: str) -> bool:
    return str(mode).strip().lower() in _TRAINABLE_FUSION_MODES


def _build_embedding_fusion_input(
    primary_feats: np.ndarray,
    secondary_feats: Optional[np.ndarray],
    *,
    secondary_weight: float,
) -> np.ndarray:
    primary = _normalize_rows_np(np.asarray(primary_feats, dtype=np.float32))
    secondary = None if secondary_feats is None else _normalize_rows_np(np.asarray(secondary_feats, dtype=np.float32))
    if secondary is None or secondary.ndim != 2 or secondary.shape[0] != primary.shape[0]:
        raise RuntimeError('Trainable embedding fusion requires aligned secondary features')
    fused = np.concatenate(
        [
            primary,
            np.asarray(float(secondary_weight), dtype=np.float32) * secondary,
        ],
        axis=1,
    ).astype(np.float32)
    return fused


class _TrainableEmbeddingFusionProjector(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        mode: str,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        mode_norm = str(mode).strip().lower()
        if mode_norm == 'trainable_linear':
            self.net = torch.nn.Linear(int(input_dim), int(output_dim))
        elif mode_norm == 'trainable_mlp':
            hidden = max(int(output_dim), int(hidden_dim))
            self.net = torch.nn.Sequential(
                torch.nn.Linear(int(input_dim), hidden),
                torch.nn.ReLU(inplace=True),
                torch.nn.Dropout(float(max(0.0, dropout))),
                torch.nn.Linear(hidden, int(output_dim)),
            )
        else:
            raise ValueError(f'Unsupported trainable fusion mode: {mode}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)


def _apply_trainable_embedding_fusion_state(
    fusion_inputs: np.ndarray,
    fusion_state: Mapping[str, Any],
    *,
    device: str = 'cpu',
    batch_size: int = 1024,
) -> np.ndarray:
    x = np.asarray(fusion_inputs, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        return x.astype(np.float32)
    mode = str(fusion_state.get('mode', 'none')).strip().lower()
    projector = _TrainableEmbeddingFusionProjector(
        int(fusion_state['input_dim']),
        int(fusion_state['output_dim']),
        mode=mode,
        hidden_dim=int(fusion_state.get('hidden_dim', fusion_state['output_dim'])),
        dropout=float(fusion_state.get('dropout', 0.0)),
    )
    projector.load_state_dict(dict(fusion_state['state_dict']), strict=True)
    projector.to(device)
    projector.eval()
    outputs: List[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, int(x.shape[0]), max(1, int(batch_size))):
            batch = torch.from_numpy(x[start : start + int(batch_size)]).to(device=device, dtype=torch.float32)
            outputs.append(projector(batch).detach().cpu().numpy().astype(np.float32))
    projector.cpu()
    return np.concatenate(outputs, axis=0).astype(np.float32)


def fit_embedding_fusion_state_from_cache(
    cache: Mapping[str, Any],
    *,
    mode: str,
    secondary_weight: float,
    output_dim: int,
    device: str,
    seed: int,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 512,
    dropout: float = 0.0,
    proto_weight: float = 1.0,
    supcon_weight: float = 0.25,
    temperature: float = 0.1,
    supcon_temperature: float = 0.1,
    momentum: float = 0.95,
) -> Optional[Dict[str, Any]]:
    mode_norm = str(mode).strip().lower()
    if not _is_trainable_embedding_fusion_mode(mode_norm):
        return None
    labels = np.asarray(cache.get('gt_labels', np.zeros((0,), dtype=int)), dtype=int)
    valid_mask = labels >= 0
    if labels.size == 0 or not np.any(valid_mask):
        return None
    fusion_inputs = _build_embedding_fusion_input(
        np.asarray(cache['query_feats'], dtype=np.float32)[valid_mask],
        None if cache.get('secondary_query_feats') is None else np.asarray(cache['secondary_query_feats'], dtype=np.float32)[valid_mask],
        secondary_weight=float(secondary_weight),
    )
    labels_valid = labels[valid_mask].astype(np.int64)
    train_ds = TensorDataset(
        torch.from_numpy(fusion_inputs.astype(np.float32)),
        torch.from_numpy(labels_valid.astype(np.int64)),
    )
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    train_loader = DataLoader(
        train_ds,
        batch_size=max(1, int(batch_size)),
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=generator,
    )
    projector = _TrainableEmbeddingFusionProjector(
        int(fusion_inputs.shape[1]),
        int(output_dim),
        mode=mode_norm,
        hidden_dim=int(hidden_dim),
        dropout=float(dropout),
    )
    projector.to(device)
    optimizer = torch.optim.AdamW(projector.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scaler = torch.cuda.amp.GradScaler(enabled=('cuda' in str(device) and torch.cuda.is_available()))
    prototype_memory = PrototypeMemory(
        active_labels=sorted(set(int(x) for x in labels_valid.tolist() if int(x) >= 0)),
        embedding_dim=int(output_dim),
        momentum=float(momentum),
        device=str(device),
    )
    loss_history: List[float] = []
    proto_history: List[float] = []
    supcon_history: List[float] = []
    for _ in range(max(1, int(epochs))):
        projector.train()
        total_loss = 0.0
        total_proto = 0.0
        total_supcon = 0.0
        batches = 0
        for batch_inputs, batch_labels in train_loader:
            batch_inputs = batch_inputs.to(device=device, dtype=torch.float32)
            batch_labels = batch_labels.to(device=device, dtype=torch.long)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=('cuda' in str(device) and torch.cuda.is_available())):
                fused = projector(batch_inputs)
                prototype_memory.update(fused.detach(), batch_labels)
                loss_proto = proto_nce_loss(fused, batch_labels, prototype_memory, temperature=float(temperature))
                loss_supcon = supervised_contrastive_loss(fused, batch_labels, temperature=float(supcon_temperature))
                loss = float(proto_weight) * loss_proto + float(supcon_weight) * loss_supcon
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            total_proto += float(loss_proto.item())
            total_supcon += float(loss_supcon.item())
            batches += 1
        loss_history.append(total_loss / max(1, batches))
        proto_history.append(total_proto / max(1, batches))
        supcon_history.append(total_supcon / max(1, batches))
    projector.cpu()
    state_dict = {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()}
    del projector
    del prototype_memory
    del optimizer
    del scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        'mode': mode_norm,
        'input_dim': int(fusion_inputs.shape[1]),
        'output_dim': int(output_dim),
        'secondary_weight': float(secondary_weight),
        'hidden_dim': int(hidden_dim),
        'dropout': float(dropout),
        'state_dict': state_dict,
        'train_epochs': int(max(1, int(epochs))),
        'train_batch_size': int(max(1, int(batch_size))),
        'train_lr': float(lr),
        'train_weight_decay': float(weight_decay),
        'loss_last': float(loss_history[-1]) if loss_history else float('nan'),
        'loss_proto_last': float(proto_history[-1]) if proto_history else float('nan'),
        'loss_supcon_last': float(supcon_history[-1]) if supcon_history else float('nan'),
    }


def build_prototype_memory_from_cache(
    cache: Mapping[str, Any],
    *,
    device: str,
    momentum: float,
    embedding_fusion_state: Optional[Mapping[str, Any]] = None,
    embedding_fusion_mode: str = 'none',
    embedding_fusion_weight: float = 0.5,
) -> Optional[PrototypeMemory]:
    labels = np.asarray(cache.get('gt_labels', np.zeros((0,), dtype=int)), dtype=int)
    valid_mask = labels >= 0
    if labels.size == 0 or not np.any(valid_mask):
        return None
    feats = _fuse_embedding_features(
        np.asarray(cache['query_feats'], dtype=np.float32)[valid_mask],
        None if cache.get('secondary_query_feats') is None else np.asarray(cache['secondary_query_feats'], dtype=np.float32)[valid_mask],
        mode=str(embedding_fusion_mode),
        secondary_weight=float(embedding_fusion_weight),
        fusion_state=embedding_fusion_state,
    )
    pm = PrototypeMemory(
        active_labels=sorted(set(int(x) for x in labels[valid_mask].tolist() if int(x) >= 0)),
        embedding_dim=int(feats.shape[1]),
        momentum=float(momentum),
        device=str(device),
    )
    pm.update(
        torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(device=str(device), dtype=torch.float32),
        torch.from_numpy(labels[valid_mask].astype(np.int64)).to(device=str(device), dtype=torch.long),
    )
    return pm


def _fit_embedding_postprocess_state(
    feats: np.ndarray,
    *,
    mode: str,
    output_dim: int,
    reg: float,
) -> Optional[Dict[str, Any]]:
    x = np.asarray(feats, dtype=np.float32)
    mode_norm = str(mode).strip().lower()
    if mode_norm == 'none' or x.ndim != 2 or x.shape[0] == 0:
        return None
    mean = x.mean(axis=0, keepdims=True).astype(np.float32)
    centered = (x - mean).astype(np.float32)
    if mode_norm == 'center':
        return {
            'mode': mode_norm,
            'mean': mean,
            'output_dim': int(centered.shape[1]),
            'reg': float(reg),
        }
    if centered.shape[0] <= 1:
        return {
            'mode': 'center',
            'mean': mean,
            'output_dim': int(centered.shape[1]),
            'reg': float(reg),
        }
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    max_dim = int(min(vt.shape[0], vt.shape[1]))
    target_dim = max_dim if int(output_dim) <= 0 else max(1, min(int(output_dim), max_dim))
    scales = (np.asarray(singular_values[:target_dim], dtype=np.float32) / np.sqrt(max(1, centered.shape[0] - 1))).astype(np.float32)
    return {
        'mode': mode_norm,
        'mean': mean,
        'components': np.asarray(vt[:target_dim].T, dtype=np.float32),
        'scales': np.clip(scales, 1e-8, None).astype(np.float32),
        'output_dim': int(target_dim),
        'reg': float(max(1e-8, reg)),
    }


def _apply_embedding_postprocess(
    feats: np.ndarray,
    state: Optional[Mapping[str, Any]],
) -> np.ndarray:
    x = np.asarray(feats, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0 or state is None:
        return x.astype(np.float32)
    mode_norm = str(state.get('mode', 'none')).strip().lower()
    if mode_norm == 'none':
        return x.astype(np.float32)
    centered = (x - np.asarray(state['mean'], dtype=np.float32)).astype(np.float32)
    if mode_norm == 'center':
        return _normalize_rows_np(centered)
    projected = centered.dot(np.asarray(state['components'], dtype=np.float32))
    if mode_norm == 'pca_whiten':
        scales = np.asarray(state['scales'], dtype=np.float32)
        reg = float(state.get('reg', 1e-4))
        projected = projected / np.sqrt(np.square(scales)[None, :] + reg)
    return _normalize_rows_np(projected.astype(np.float32))


def _fuse_embedding_features(
    primary_feats: np.ndarray,
    secondary_feats: Optional[np.ndarray],
    *,
    mode: str,
    secondary_weight: float,
    fusion_state: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    primary = np.asarray(primary_feats, dtype=np.float32)
    mode_norm = str(mode).strip().lower()
    if primary.ndim != 2 or primary.shape[0] == 0 or mode_norm == 'none':
        return primary.astype(np.float32)
    if _is_trainable_embedding_fusion_mode(mode_norm):
        if fusion_state is None:
            raise RuntimeError(f'Embedding fusion mode={mode_norm} requires a trained embedding_fusion_state')
        fusion_inputs = _build_embedding_fusion_input(
            primary,
            secondary_feats,
            secondary_weight=float(fusion_state.get('secondary_weight', secondary_weight)),
        )
        return _apply_trainable_embedding_fusion_state(
            fusion_inputs,
            fusion_state,
            device='cpu',
        )
    secondary = None if secondary_feats is None else np.asarray(secondary_feats, dtype=np.float32)
    if secondary is None or secondary.ndim != 2 or secondary.shape[0] != primary.shape[0]:
        return primary.astype(np.float32)
    primary_norm = _normalize_rows_np(primary)
    secondary_norm = _normalize_rows_np(secondary)
    if mode_norm == 'concat':
        fused = np.concatenate(
            [
                primary_norm,
                np.asarray(float(secondary_weight), dtype=np.float32) * secondary_norm,
            ],
            axis=1,
        ).astype(np.float32)
        return _normalize_rows_np(fused)
    return primary.astype(np.float32)


def _extract_secondary_backbone_features(
    wl_dataset,
    image_preprocess,
    *,
    backbone_variant: str,
    device: str,
    batch_size: int,
    apply_image_preprocess: bool,
) -> Optional[np.ndarray]:
    encoder = _get_secondary_backbone_encoder(backbone_variant, device=str(device))
    if encoder is None or wl_dataset is None or len(wl_dataset) == 0:
        return None
    records = []
    if hasattr(wl_dataset, 'metadata') and getattr(wl_dataset, 'metadata', None) is not None and len(wl_dataset.metadata) > 0:
        records = wl_dataset.metadata.reset_index(drop=True).to_dict('records')
    batch_images: List[Image.Image] = []
    feat_chunks: List[np.ndarray] = []
    for idx in range(len(wl_dataset)):
        sample = wl_dataset[int(idx)]
        image = sample[0] if isinstance(sample, (list, tuple)) else sample
        image = _coerce_image_to_pil_rgb(image)
        if bool(apply_image_preprocess) and image_preprocess is not None:
            record = records[int(idx)] if idx < len(records) else {}
            image = image_preprocess(image, record)
        batch_images.append(image)
        if len(batch_images) >= max(1, int(batch_size)):
            feat_chunks.append(encoder.encode_batch(batch_images))
            batch_images = []
    if batch_images:
        feat_chunks.append(encoder.encode_batch(batch_images))
    if not feat_chunks:
        return None
    return _normalize_rows_np(np.concatenate(feat_chunks, axis=0))


def _reciprocal_topk_mask(similarity: np.ndarray, topk: int) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    out = np.zeros((n, n), dtype=np.float32)
    if n <= 1 or int(topk) <= 0:
        return out
    for i, j in _mutual_topk_pairs_np(sim, topk=int(topk)):
        out[i, j] = 1.0
        out[j, i] = 1.0
    np.fill_diagonal(out, 0.0)
    return out


def _salamander_foreground_prior_np(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    r = arr[..., 0:1]
    g = arr[..., 1:2]
    b = arr[..., 2:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    saturation = np.max(arr, axis=2, keepdims=True) - np.min(arr, axis=2, keepdims=True)
    yellow = np.clip(np.minimum(r, g) - 0.75 * b, 0.0, None)
    dark = np.clip(0.55 - luminance, 0.0, None) / 0.55
    attention = 0.50 * yellow + 0.30 * dark + 0.20 * saturation
    denom = np.max(attention, axis=(0, 1), keepdims=True)
    attention = attention / np.clip(denom, 1e-6, None)
    return np.clip(attention.astype(np.float32), 0.0, 1.0)


def _pairwise_exp_similarity(values: np.ndarray, scale: float) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float32).reshape(int(values.shape[0]), -1)
    if flat.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    diff = np.mean(np.abs(flat[:, None, :] - flat[None, :, :]), axis=-1)
    sim = np.exp(-diff / max(1e-6, float(scale))).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    return sim


def _compute_salamander_pair_descriptor_cache(
    wl_dataset,
    image_preprocess,
    *,
    image_size: int,
    stripe_count: int = 4,
) -> Optional[Dict[str, np.ndarray]]:
    if wl_dataset is None or len(wl_dataset) == 0:
        return None
    metadata_records = wl_dataset.metadata.reset_index(drop=True).to_dict('records')
    rgb_mean: List[np.ndarray] = []
    rgb_std: List[np.ndarray] = []
    stripe_rgb_mean: List[np.ndarray] = []
    stripe_luma_std: List[np.ndarray] = []
    fg_profile: List[np.ndarray] = []
    fg_coverage: List[float] = []
    aspect_ratio: List[float] = []
    target_size = int(max(32, image_size))
    stripe_count = int(max(2, stripe_count))
    for idx in range(len(wl_dataset)):
        sample = wl_dataset[int(idx)]
        image = sample[0] if isinstance(sample, (list, tuple)) else sample
        image = _coerce_image_to_pil_rgb(image)
        orig_w, orig_h = image.size
        record = metadata_records[int(idx)] if idx < len(metadata_records) else {}
        if image_preprocess is not None:
            image = image_preprocess(image, record)
        image = image.resize((target_size, target_size), Image.BILINEAR).convert('RGB')
        arr = np.asarray(image, dtype=np.float32) / 255.0
        luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
        fg = _salamander_foreground_prior_np(arr)[..., 0]
        rgb_mean.append(arr.reshape(-1, 3).mean(axis=0).astype(np.float32))
        rgb_std.append(arr.reshape(-1, 3).std(axis=0).astype(np.float32))
        stripe_rgb_parts = []
        stripe_luma_parts = []
        stripe_fg_parts = []
        for stripe in np.array_split(np.arange(target_size), stripe_count):
            region_rgb = arr[stripe, :, :]
            region_luma = luma[stripe, :]
            region_fg = fg[stripe, :]
            stripe_rgb_parts.append(region_rgb.reshape(-1, 3).mean(axis=0).astype(np.float32))
            stripe_luma_parts.append(np.asarray(region_luma.std(), dtype=np.float32))
            stripe_fg_parts.append(np.asarray(region_fg.mean(), dtype=np.float32))
        stripe_rgb_mean.append(np.stack(stripe_rgb_parts, axis=0).astype(np.float32))
        stripe_luma_std.append(np.asarray(stripe_luma_parts, dtype=np.float32))
        fg_profile.append(np.asarray(stripe_fg_parts, dtype=np.float32))
        fg_coverage.append(float(np.mean(fg)))
        aspect_ratio.append(float(orig_h) / max(1.0, float(orig_w)))
    return {
        'rgb_mean': np.stack(rgb_mean, axis=0).astype(np.float32),
        'rgb_std': np.stack(rgb_std, axis=0).astype(np.float32),
        'stripe_rgb_mean': np.stack(stripe_rgb_mean, axis=0).astype(np.float32),
        'stripe_luma_std': np.stack(stripe_luma_std, axis=0).astype(np.float32),
        'fg_profile': np.stack(fg_profile, axis=0).astype(np.float32),
        'fg_coverage': np.asarray(fg_coverage, dtype=np.float32),
        'aspect_ratio': np.asarray(aspect_ratio, dtype=np.float32),
    }


def _build_salamander_pair_aux_evidence(
    sample_similarity: np.ndarray,
    descriptor_cache: Optional[Mapping[str, np.ndarray]],
    *,
    topk: int,
) -> Optional[Dict[str, np.ndarray]]:
    if descriptor_cache is None:
        return None
    n = int(np.asarray(sample_similarity).shape[0])
    if n <= 1:
        return None
    candidate_mask = _candidate_topk_mask(sample_similarity, topk=int(topk))
    rgb_stats = np.concatenate(
        [
            np.asarray(descriptor_cache['rgb_mean'], dtype=np.float32),
            np.asarray(descriptor_cache['rgb_std'], dtype=np.float32),
        ],
        axis=1,
    )
    color_score = _pairwise_exp_similarity(rgb_stats, scale=0.18)
    stripe_score = _pairwise_exp_similarity(np.asarray(descriptor_cache['stripe_rgb_mean'], dtype=np.float32), scale=0.14)
    texture_score = _pairwise_exp_similarity(np.asarray(descriptor_cache['stripe_luma_std'], dtype=np.float32), scale=0.10)
    fg_profile_score = _pairwise_exp_similarity(np.asarray(descriptor_cache['fg_profile'], dtype=np.float32), scale=0.16)
    fg_cov_score = _pairwise_exp_similarity(np.asarray(descriptor_cache['fg_coverage'], dtype=np.float32)[:, None], scale=0.12)
    aspect_score = _pairwise_exp_similarity(np.log(np.clip(np.asarray(descriptor_cache['aspect_ratio'], dtype=np.float32), 1e-4, None))[:, None], scale=0.35)
    fg_score = np.clip(0.65 * fg_profile_score + 0.35 * fg_cov_score, 0.0, 1.0).astype(np.float32)
    raw_score = np.clip(
        0.32 * color_score
        + 0.30 * stripe_score
        + 0.18 * texture_score
        + 0.15 * fg_score
        + 0.05 * aspect_score,
        0.0,
        1.0,
    ).astype(np.float32)
    verifier_score = np.where(candidate_mask, raw_score, 0.0).astype(np.float32)
    np.fill_diagonal(verifier_score, 0.0)
    return {
        'pair_verifier_score': verifier_score,
        'pair_verifier_candidate': candidate_mask.astype(np.float32),
        'pair_color_score': color_score.astype(np.float32),
        'pair_stripe_score': stripe_score.astype(np.float32),
        'pair_texture_score': texture_score.astype(np.float32),
        'pair_fg_score': fg_score.astype(np.float32),
        'pair_aspect_score': aspect_score.astype(np.float32),
    }


def _build_secondary_backbone_pair_aux_evidence(
    primary_similarity: np.ndarray,
    secondary_features: Optional[np.ndarray],
    *,
    topk: int,
) -> Optional[Dict[str, np.ndarray]]:
    feats = None if secondary_features is None else np.asarray(secondary_features, dtype=np.float32)
    if feats is None or feats.ndim != 2 or feats.shape[0] <= 1:
        return None
    primary_sim = np.asarray(primary_similarity, dtype=np.float32)
    if primary_sim.shape[0] != feats.shape[0]:
        return None
    secondary_feats = _normalize_rows_np(feats)
    secondary_sim = secondary_feats.dot(secondary_feats.T).astype(np.float32)
    primary_strength = np.clip((primary_sim + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    secondary_strength = np.clip((secondary_sim + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    agreement = np.clip(1.0 - 0.5 * np.abs(primary_sim - secondary_sim), 0.0, 1.0).astype(np.float32)
    blended = np.clip(0.5 * (primary_strength + secondary_strength), 0.0, 1.0).astype(np.float32)
    delta = np.clip(0.25 * (secondary_sim - primary_sim) + 0.5, 0.0, 1.0).astype(np.float32)
    reciprocal = _reciprocal_topk_mask(secondary_sim, topk=int(topk))
    candidate = _candidate_topk_mask(primary_sim, topk=int(topk)) | _candidate_topk_mask(secondary_sim, topk=int(topk))
    for arr in (secondary_strength, agreement, blended, delta, reciprocal):
        np.fill_diagonal(arr, 0.0)
    return {
        'secondary_similarity_score': secondary_strength,
        'secondary_reciprocal_score': reciprocal,
        'secondary_agreement_score': agreement,
        'secondary_blend_score': blended,
        'secondary_delta_score': delta,
        'secondary_candidate': candidate.astype(np.float32),
    }


def _merge_pair_aux_evidence(*parts: Optional[Mapping[str, np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
    merged: Dict[str, np.ndarray] = {}
    for part in parts:
        if part is None:
            continue
        for key, value in part.items():
            merged[str(key)] = np.asarray(value, dtype=np.float32)
    return merged or None


def _save_v4_edge_debug(args, dataset_name: str, record: Mapping[str, Any]) -> None:
    if not bool(getattr(args, 'v4_edge_debug_json', False)):
        return
    debug_dir = os.path.join(str(getattr(args, 'out_dir', '.')), str(dataset_name))
    _append_jsonl(os.path.join(debug_dir, 'v4_edge_debug.jsonl'), record)


def _format_v4_edge_debug_summary(prefix: str, metrics: Mapping[str, Any]) -> str:
    return (
        f'{prefix} edge_keep_ratio={float(metrics.get("edge_keep_ratio", float("nan"))):.4f} '
        f'| high_conf_edge_ratio={float(metrics.get("high_confidence_edge_ratio", float("nan"))):.4f} '
        f'| mean_adaptive_alpha_ss={float(metrics.get("mean_adaptive_alpha_ss", float("nan"))):.4f} '
        f'| local_supported_edge_ratio={float(metrics.get("local_supported_edge_ratio", float("nan"))):.4f} '
        f'| local_nonzero_ratio={float(metrics.get("local_nonzero_ratio", float("nan"))):.4f} '
        f'| local_positive_all/eval={float(metrics.get("local_positive_ratio_all", float("nan"))):.4f}/{float(metrics.get("local_positive_ratio_eval", float("nan"))):.4f} '
        f'| local_raw_p50/p90/max={float(metrics.get("local_raw_p50", float("nan"))):.4f}/{float(metrics.get("local_raw_p90", float("nan"))):.4f}/{float(metrics.get("local_raw_max", float("nan"))):.4f} '
        f'| local_raw_gt_050/055/060={float(metrics.get("local_raw_gt_050_ratio", float("nan"))):.4f}/{float(metrics.get("local_raw_gt_055_ratio", float("nan"))):.4f}/{float(metrics.get("local_raw_gt_060_ratio", float("nan"))):.4f} '
        f'| local_match_count_p50/p90/max={float(metrics.get("local_match_count_norm_p50", float("nan"))):.4f}/{float(metrics.get("local_match_count_norm_p90", float("nan"))):.4f}/{float(metrics.get("local_match_count_norm_max", float("nan"))):.4f} '
        f'| local_match_conf_p50/p90/max={float(metrics.get("local_match_conf_p50", float("nan"))):.4f}/{float(metrics.get("local_match_conf_p90", float("nan"))):.4f}/{float(metrics.get("local_match_conf_max", float("nan"))):.4f} '
        f'| local_ransac_p50/p90/max={float(metrics.get("local_ransac_inlier_p50", float("nan"))):.4f}/{float(metrics.get("local_ransac_inlier_p90", float("nan"))):.4f}/{float(metrics.get("local_ransac_inlier_max", float("nan"))):.4f} '
        f'| margin_gate_ratio={float(metrics.get("margin_gate_ratio", float("nan"))):.4f} '
        f'| strong_margin_gate_ratio={float(metrics.get("strong_margin_gate_ratio", float("nan"))):.4f} '
        f'| strength_gate_ratio={float(metrics.get("strength_gate_ratio", float("nan"))):.4f} '
        f'| reciprocal_margin_gate_ratio={float(metrics.get("reciprocal_margin_gate_ratio", float("nan"))):.4f} '
        f'| reciprocal_overlap_gate_ratio={float(metrics.get("reciprocal_overlap_gate_ratio", float("nan"))):.4f} '
        f'| reciprocal_core_gate_ratio={float(metrics.get("reciprocal_core_gate_ratio", float("nan"))):.4f} '
        f'| safe_degree_pair_ratio={float(metrics.get("safe_degree_pair_ratio", float("nan"))):.4f} '
        f'| high_degree_node_ratio={float(metrics.get("high_degree_node_ratio", float("nan"))):.4f} '
        f'| high_degree_threshold={float(metrics.get("high_degree_threshold", float("nan"))):.1f} '
        f'| reciprocal_gate_ratio={float(metrics.get("reciprocal_gate_ratio", float("nan"))):.4f} '
        f'| local_gate_ratio={float(metrics.get("local_gate_ratio", float("nan"))):.4f} '
        f'| overlap_gate_ratio={float(metrics.get("overlap_gate_ratio", float("nan"))):.4f} '
        f'| global_only_gate_ratio={float(metrics.get("global_only_gate_ratio", float("nan"))):.4f} '
        f'| reciprocal_nonzero_ratio={float(metrics.get("reciprocal_nonzero_ratio", float("nan"))):.4f} '
        f'| reciprocal_pair_count={int(metrics.get("reciprocal_pair_count", 0)) if not np.isnan(float(metrics.get("reciprocal_pair_count", 0))) else 0} '
        f'| kept_reciprocal_ratio={float(metrics.get("kept_reciprocal_ratio", float("nan"))):.4f} '
        f'| kept_local/global_only/multi={float(metrics.get("kept_local_ratio", float("nan"))):.4f}/{float(metrics.get("kept_global_only_ratio", float("nan"))):.4f}/{float(metrics.get("kept_multi_evidence_ratio", float("nan"))):.4f} '
        f'| local_score_p50/p90/max={float(metrics.get("local_score_p50", float("nan"))):.4f}/{float(metrics.get("local_score_p90", float("nan"))):.4f}/{float(metrics.get("local_score_max", float("nan"))):.4f} '
        f'| kept_degree_p50/p90={float(metrics.get("kept_degree_p50", float("nan"))):.2f}/{float(metrics.get("kept_degree_p90", float("nan"))):.2f} '
        f'| prekeep_degree_p50/p90={float(metrics.get("prekeep_degree_p50", float("nan"))):.2f}/{float(metrics.get("prekeep_degree_p90", float("nan"))):.2f} '
        f'| kept_high_degree_pair_ratio={float(metrics.get("kept_high_degree_pair_ratio", float("nan"))):.4f} '
        f'| isolated_keep_ratio={float(metrics.get("isolated_keep_ratio", float("nan"))):.4f} '
        f'| neighbor_overlap_p50/p90={float(metrics.get("neighbor_overlap_p50", float("nan"))):.4f}/{float(metrics.get("neighbor_overlap_p90", float("nan"))):.4f} '
        f'| threshold_edge_ratio={float(metrics.get("threshold_edge_ratio", float("nan"))):.4f} '
        f'| threshold_degree_p50/p90={float(metrics.get("threshold_degree_p50", float("nan"))):.2f}/{float(metrics.get("threshold_degree_p90", float("nan"))):.2f} '
        f'| threshold_isolated_ratio={float(metrics.get("threshold_isolated_ratio", float("nan"))):.4f} '
        f'| threshold_component_count={int(metrics.get("threshold_component_count", 0)) if not np.isnan(float(metrics.get("threshold_component_count", 0))) else 0} '
        f'| giant_component_ratio={float(metrics.get("giant_component_ratio", float("nan"))):.4f} '
        f'| giant_keep/global_only/local/recip/multi={float(metrics.get("giant_keep_edge_ratio", float("nan"))):.4f}/{float(metrics.get("giant_global_only_ratio", float("nan"))):.4f}/{float(metrics.get("giant_local_ratio", float("nan"))):.4f}/{float(metrics.get("giant_reciprocal_ratio", float("nan"))):.4f}/{float(metrics.get("giant_multi_evidence_ratio", float("nan"))):.4f} '
        f'| boundary_keep/global_only/local/recip/multi={float(metrics.get("boundary_keep_edge_ratio", float("nan"))):.4f}/{float(metrics.get("boundary_global_only_ratio", float("nan"))):.4f}/{float(metrics.get("boundary_local_ratio", float("nan"))):.4f}/{float(metrics.get("boundary_reciprocal_ratio", float("nan"))):.4f}/{float(metrics.get("boundary_multi_evidence_ratio", float("nan"))):.4f} '
        f'| micro_merge_before/after/candidates/pairs={int(metrics.get("micro_cluster_count_before", 0))}/{int(metrics.get("micro_cluster_count_after", 0))}/{int(metrics.get("micro_cluster_candidate_count", 0))}/{int(metrics.get("micro_cluster_merge_pairs", 0))} '
        f'| global_margin_p50/p90={float(metrics.get("global_margin_p50", float("nan"))):.4f}/{float(metrics.get("global_margin_p90", float("nan"))):.4f} '
        f'| reciprocal_support_p50/p90={float(metrics.get("reciprocal_support_p50", float("nan"))):.4f}/{float(metrics.get("reciprocal_support_p90", float("nan"))):.4f} '
        f'| recip_no_local_kept/boundary={float(metrics.get("kept_recip_no_local_ratio", float("nan"))):.4f}/{float(metrics.get("boundary_recip_no_local_ratio", float("nan"))):.4f} '
        f'| hflip enabled/cos_p50/p90/gain_p50/p90={float(metrics.get("eval_hflip_tta_enabled", 0.0)):.0f}/'
        f'{float(metrics.get("hflip_feat_cos_p50", float("nan"))):.4f}/'
        f'{float(metrics.get("hflip_feat_cos_p90", float("nan"))):.4f}/'
        f'{float(metrics.get("hflip_top1_gain_p50", float("nan"))):.4f}/'
        f'{float(metrics.get("hflip_top1_gain_p90", float("nan"))):.4f} '
        f'| proto top1_p50/p90 margin_p50/p90 reject_thr/margin='
        f'{float(metrics.get("proto_top1_p50", float("nan"))):.4f}/'
        f'{float(metrics.get("proto_top1_p90", float("nan"))):.4f}/'
        f'{float(metrics.get("proto_margin_p50", float("nan"))):.4f}/'
        f'{float(metrics.get("proto_margin_p90", float("nan"))):.4f}/'
        f'{float(metrics.get("proto_reject_threshold_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("proto_reject_margin_ratio", float("nan"))):.4f} '
        f'| learned_edge enabled/blend/pairs/posrate={float(metrics.get("learned_edge_scorer_enabled", 0.0)):.0f}/'
        f'{float(metrics.get("learned_edge_scorer_blend", float("nan"))):.2f}/'
        f'{int(metrics.get("learned_edge_scorer_train_pairs", 0)) if not np.isnan(float(metrics.get("learned_edge_scorer_train_pairs", 0))) else 0}/'
        f'{float(metrics.get("learned_edge_scorer_train_positive_rate", float("nan"))):.4f} '
        f'| pair_verifier cand/p50/p90={float(metrics.get("pair_verifier_candidate_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("pair_verifier_score_p50", float("nan"))):.4f}/'
        f'{float(metrics.get("pair_verifier_score_p90", float("nan"))):.4f}'
    )


def _format_v4_bucket_debug_summary(prefix: str, metrics: Mapping[str, Any]) -> str:
    return (
        f'{prefix} keep_buckets recip_only/recip_no_local/recip_local/local_only/global_only/highdeg/boundary='
        f'{float(metrics.get("bucket_reciprocal_only_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("bucket_reciprocal_no_local_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("bucket_reciprocal_local_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("bucket_local_only_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("bucket_global_only_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("bucket_high_degree_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("bucket_boundary_ratio", float("nan"))):.4f} '
        f'| roles giant_interior/boundary/non_giant_interior='
        f'{float(metrics.get("role_giant_interior_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("role_giant_boundary_ratio", float("nan"))):.4f}/'
        f'{float(metrics.get("role_non_giant_interior_ratio", float("nan"))):.4f} '
        f'| conf giant_p50/p90={float(metrics.get("giant_confidence_p50", float("nan"))):.4f}/{float(metrics.get("giant_confidence_p90", float("nan"))):.4f} '
        f'| conf boundary_p50/p90={float(metrics.get("boundary_confidence_p50", float("nan"))):.4f}/{float(metrics.get("boundary_confidence_p90", float("nan"))):.4f} '
        f'| split_large backend={_display_cluster_backend_name(metrics.get("large_split_backend", "") or "none")} '
        f'before/after/applied/rounds/trigger='
        f'{int(metrics.get("large_split_count_before", 0))}/'
        f'{int(metrics.get("large_split_count_after", 0))}/'
        f'{int(metrics.get("large_split_applied_clusters", 0))}/'
        f'{int(metrics.get("large_split_rounds", 0))}/'
        f'{int(metrics.get("large_split_trigger_size", 0))} '
        f'| small_rescue before/after/candidates/merged/threshold='
        f'{int(metrics.get("small_cluster_rescue_count_before", 0))}/'
        f'{int(metrics.get("small_cluster_rescue_count_after", 0))}/'
        f'{int(metrics.get("small_cluster_rescue_candidate_count", 0))}/'
        f'{int(metrics.get("small_cluster_rescue_merged", 0))}/'
        f'{float(metrics.get("small_cluster_rescue_threshold", float("nan"))):.4f} '
        f'| small_rescue conf/margin/tmax/topklarge/distinct='
        f'{float(metrics.get("small_cluster_rescue_conf_min", float("nan"))):.4f}/'
        f'{float(metrics.get("small_cluster_rescue_margin", float("nan"))):.4f}/'
        f'{int(metrics.get("small_cluster_rescue_target_max_size", 0))}/'
        f'{int(metrics.get("small_cluster_rescue_forbid_topk_largest", 0))}/'
        f'{int(metrics.get("small_cluster_rescue_min_distinct_target_members", 0))} '
        f'| small_rescue reject_large/support/target/conf/margin='
        f'{int(metrics.get("small_cluster_rescue_reject_large_target", 0))}/'
        f'{int(metrics.get("small_cluster_rescue_reject_support", 0))}/'
        f'{int(metrics.get("small_cluster_rescue_reject_target_members", 0))}/'
        f'{int(metrics.get("small_cluster_rescue_reject_conf", 0))}/'
        f'{int(metrics.get("small_cluster_rescue_reject_margin", 0))}'
    )


def _format_v4_val_precision_summary(prefix: str, metrics: Mapping[str, Any]) -> str:
    return (
        f'{prefix} val_precision all/recip_only/recip_no_local/recip_local/local_only/global_only/highdeg/boundary='
        f'{float(metrics.get("val_edge_precision_all", float("nan"))):.4f}/'
        f'{float(metrics.get("val_edge_precision_reciprocal_only", float("nan"))):.4f}/'
        f'{float(metrics.get("val_edge_precision_reciprocal_no_local", float("nan"))):.4f}/'
        f'{float(metrics.get("val_edge_precision_reciprocal_local", float("nan"))):.4f}/'
        f'{float(metrics.get("val_edge_precision_local_only", float("nan"))):.4f}/'
        f'{float(metrics.get("val_edge_precision_global_only", float("nan"))):.4f}/'
        f'{float(metrics.get("val_edge_precision_high_degree", float("nan"))):.4f}/'
        f'{float(metrics.get("val_edge_precision_boundary", float("nan"))):.4f}'
    )


def _print_v4_edge_debug_summary(prefix: str, metrics: Mapping[str, Any]) -> None:
    print(_format_v4_edge_debug_summary(prefix, metrics))


def _node_top2_margin(similarity: np.ndarray) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    work = np.array(sim, copy=True)
    np.fill_diagonal(work, -1e9)
    if n == 1:
        return np.ones((1,), dtype=np.float32)
    order = np.argsort(work, axis=1)
    top1 = work[np.arange(n), order[:, -1]]
    top2 = work[np.arange(n), order[:, -2]]
    return np.clip(top1 - top2, 0.0, 1.0).astype(np.float32)


def _neighbor_overlap_matrix(similarity: np.ndarray, topk: int) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n <= 1 or int(topk) <= 0:
        return np.zeros_like(sim, dtype=np.float32)
    candidate_count = min(n, max(2, int(topk) + 1))
    work = np.array(sim, copy=True)
    np.fill_diagonal(work, -1e9)
    order = np.argsort(work, axis=1)[:, -candidate_count:]
    neighbors: List[set] = []
    for i in range(n):
        neigh = [int(j) for j in order[i].tolist() if int(j) != i]
        if len(neigh) > int(topk):
            neigh = neigh[-int(topk):]
        neighbors.append(set(neigh))
    overlap = np.zeros((n, n), dtype=np.float32)
    denom = float(max(1, int(topk)))
    for i in range(n):
        if not neighbors[i]:
            continue
        for j in range(i + 1, n):
            if not neighbors[j]:
                continue
            shared = len(neighbors[i] & neighbors[j])
            if shared <= 0:
                continue
            value = float(shared / denom)
            overlap[i, j] = value
            overlap[j, i] = value
    return overlap


def _reciprocal_support_matrix(similarity: np.ndarray, topk: int) -> np.ndarray:
    sim = np.asarray(similarity, dtype=np.float32)
    n = int(sim.shape[0])
    if n <= 1 or topk <= 0:
        return np.zeros_like(sim, dtype=np.float32)
    candidate_count = min(n, max(2, int(topk) + 1))
    order = np.argsort(sim, axis=1)[:, -candidate_count:]
    rank_maps: List[Dict[int, int]] = []
    for i in range(n):
        neigh = [int(j) for j in order[i].tolist() if int(j) != i]
        if len(neigh) > int(topk):
            neigh = neigh[-int(topk):]
        rank_maps.append({int(j): idx for idx, j in enumerate(neigh)})
    support = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j, rank_ij in rank_maps[i].items():
            rank_ji = rank_maps[j].get(i)
            if rank_ji is None:
                continue
            denom = max(1.0, float(2 * max(1, int(topk)) - 2))
            value = float((max(1, int(topk)) - rank_ij) + (max(1, int(topk)) - rank_ji))
            support[i, j] = np.clip(value / denom, 0.0, 1.0)
            support[j, i] = support[i, j]
    return support


def _quantile_unit_interval_matrix(
    values: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
    lower_q: float = 10.0,
    upper_q: float = 90.0,
    fill_value: float = 0.0,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    tri_mask = np.triu(np.ones_like(arr, dtype=bool), k=1)
    if valid_mask is not None:
        tri_mask = tri_mask & np.asarray(valid_mask, dtype=bool)
    samples = arr[tri_mask]
    if samples.size <= 1:
        out = np.full_like(arr, float(fill_value), dtype=np.float32)
        np.fill_diagonal(out, 0.0)
        return out
    lo = float(np.percentile(samples, float(lower_q)))
    hi = float(np.percentile(samples, float(upper_q)))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-6:
        lo = float(np.min(samples))
        hi = float(np.max(samples))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-6:
        out = np.full_like(arr, float(fill_value), dtype=np.float32)
        np.fill_diagonal(out, 0.0)
        return out
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    if valid_mask is not None:
        norm = np.where(np.asarray(valid_mask, dtype=bool), norm, float(fill_value))
    np.fill_diagonal(norm, 0.0)
    return norm


def _edge_feature_stack(edge_evidence: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    feature_names = [
        'global_strength_score',
        'global_margin_score',
        'reciprocal_support_score',
        'local_strength_score',
        'neighbor_overlap',
        'local_valid',
        'safe_degree_pair',
    ]
    features = [
        np.asarray(edge_evidence['global_strength_score'], dtype=np.float32),
        np.asarray(edge_evidence['global_margin_score'], dtype=np.float32),
        np.asarray(edge_evidence['reciprocal_support_score'], dtype=np.float32),
        np.asarray(edge_evidence['local_strength_score'], dtype=np.float32),
        np.asarray(edge_evidence['neighbor_overlap'], dtype=np.float32),
        np.asarray(edge_evidence['local_valid'], dtype=np.float32),
        np.asarray(edge_evidence['safe_degree_pair'], dtype=np.float32),
    ]
    optional_names = [
        'pair_verifier_score',
        'pair_verifier_candidate',
        'pair_color_score',
        'pair_stripe_score',
        'pair_texture_score',
        'pair_fg_score',
        'pair_aspect_score',
        'secondary_similarity_score',
        'secondary_reciprocal_score',
        'secondary_agreement_score',
        'secondary_blend_score',
        'secondary_delta_score',
    ]
    for name in optional_names:
        if name in edge_evidence:
            features.append(np.asarray(edge_evidence[name], dtype=np.float32))
            feature_names.append(name)
    stack = np.stack(features, axis=-1).astype(np.float32)
    return stack, feature_names


def _fit_linear_edge_scorer_from_evidence(
    edge_evidence: Mapping[str, np.ndarray],
    gt_labels: np.ndarray,
    *,
    max_pairs: int = 60000,
    min_positive_pairs: int = 64,
) -> Optional[Dict[str, Any]]:
    labels = np.asarray(gt_labels, dtype=int)
    n = int(labels.shape[0])
    if n <= 1:
        return None
    valid_nodes = labels >= 0
    if int(np.sum(valid_nodes)) <= 1:
        return None
    feat_stack, feature_names = _edge_feature_stack(edge_evidence)
    tri_i, tri_j = np.triu_indices(n, k=1)
    valid_pairs = valid_nodes[tri_i] & valid_nodes[tri_j]
    if 'pair_verifier_candidate' in edge_evidence:
        candidate = np.asarray(edge_evidence['pair_verifier_candidate'], dtype=np.float32) > 0.0
        candidate_pairs = candidate[tri_i, tri_j]
        candidate_valid = valid_pairs & candidate_pairs
        if np.any(candidate_valid):
            cand_y = (labels[tri_i[candidate_valid]] == labels[tri_j[candidate_valid]]).astype(np.int32)
            if np.count_nonzero(cand_y == 1) >= int(min_positive_pairs) and np.count_nonzero(cand_y == 0) >= int(min_positive_pairs):
                valid_pairs = candidate_valid
    if not np.any(valid_pairs):
        return None
    tri_i = tri_i[valid_pairs]
    tri_j = tri_j[valid_pairs]
    y_all = (labels[tri_i] == labels[tri_j]).astype(np.int32)
    pos_idx = np.where(y_all == 1)[0]
    neg_idx = np.where(y_all == 0)[0]
    if pos_idx.size < int(min_positive_pairs) or neg_idx.size < int(min_positive_pairs):
        return None
    rng = np.random.RandomState(42)
    if int(max_pairs) > 0:
        per_class_cap = max(1, int(max_pairs) // 2)
        if pos_idx.size > per_class_cap:
            pos_idx = rng.choice(pos_idx, size=per_class_cap, replace=False)
        if neg_idx.size > per_class_cap:
            neg_idx = rng.choice(neg_idx, size=per_class_cap, replace=False)
    keep_idx = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(keep_idx)
    X = feat_stack[tri_i[keep_idx], tri_j[keep_idx], :]
    y = y_all[keep_idx]
    if X.shape[0] <= 4 or len(np.unique(y)) < 2:
        return None
    try:
        from sklearn.linear_model import LogisticRegression  # lazy import: optional when edge scorer is disabled
    except Exception:
        return None
    model = LogisticRegression(
        class_weight='balanced',
        solver='liblinear',
        max_iter=200,
        random_state=42,
    )
    model.fit(X, y)
    return {
        'feature_names': list(feature_names),
        'coef': np.asarray(model.coef_[0], dtype=np.float32),
        'intercept': float(model.intercept_[0]),
        'train_pairs': int(X.shape[0]),
        'train_positive_rate': float(np.mean(y)),
    }


def _apply_linear_edge_scorer(
    edge_evidence: Mapping[str, np.ndarray],
    learned_edge_scorer: Optional[Mapping[str, Any]],
    *,
    blend: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    manual_conf = np.asarray(edge_evidence['edge_confidence'], dtype=np.float32)
    if learned_edge_scorer is None:
        return manual_conf, {
            'enabled': 0.0,
            'blend': float(blend),
            'train_pairs': 0.0,
            'train_positive_rate': float('nan'),
        }
    feat_stack, feature_names = _edge_feature_stack(edge_evidence)
    coef = np.asarray(learned_edge_scorer.get('coef', np.zeros((feat_stack.shape[-1],), dtype=np.float32)), dtype=np.float32).reshape(-1)
    intercept = float(learned_edge_scorer.get('intercept', 0.0))
    if coef.size != feat_stack.shape[-1]:
        return manual_conf, {
            'enabled': 0.0,
            'blend': float(blend),
            'train_pairs': 0.0,
            'train_positive_rate': float('nan'),
        }
    logits = np.tensordot(feat_stack, coef, axes=([-1], [0])) + intercept
    learned_conf = (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).astype(np.float32)
    np.fill_diagonal(learned_conf, 0.0)
    mix = np.clip((1.0 - float(blend)) * manual_conf + float(blend) * learned_conf, 0.0, 1.0).astype(np.float32)
    stats: Dict[str, Any] = {
        'enabled': 1.0,
        'blend': float(blend),
        'train_pairs': float(learned_edge_scorer.get('train_pairs', 0)),
        'train_positive_rate': float(learned_edge_scorer.get('train_positive_rate', float('nan'))),
    }
    for idx, name in enumerate(feature_names):
        stats[f'coef_{name}'] = float(coef[idx])
    return mix, stats


def build_edge_evidence(
    query_features_qe: np.ndarray,
    sample_similarity: np.ndarray,
    local_similarity: Optional[np.ndarray],
    graph_min_confidence: float,
    base_alpha_ss: float,
    reciprocal_topk: int,
    feature_normalization: str = 'robust_quantile',
    weight_global_strength: float = 0.35,
    weight_global_margin: float = 0.25,
    weight_reciprocal: float = 0.20,
    weight_local: float = 0.20,
    local_gate_threshold: float = 0.50,
    recip_only_threshold_bonus: float = 0.06,
    recip_no_local_threshold_bonus: float = 0.0,
    bridge_suppression_giant_ratio: float = 0.0,
    bridge_suppression_threshold_penalty: float = 0.0,
    bridge_suppression_overlap_max: float = 0.22,
    pair_aux_evidence: Optional[Mapping[str, np.ndarray]] = None,
    learned_edge_scorer: Optional[Mapping[str, Any]] = None,
    learned_edge_scorer_blend: float = 0.50,
) -> Dict[str, np.ndarray]:
    global_sim = np.asarray(sample_similarity, dtype=np.float32)
    n = int(global_sim.shape[0])
    if local_similarity is None or np.asarray(local_similarity).shape != global_sim.shape:
        local_sim = np.zeros_like(global_sim, dtype=np.float32)
    else:
        local_sim = np.asarray(local_similarity, dtype=np.float32)
    global_strength = np.clip((global_sim + 1.0) * 0.5, 0.0, 1.0)
    local_valid = np.abs(local_sim) > 1e-6
    local_strength = np.where(local_valid, np.clip((local_sim + 1.0) * 0.5, 0.0, 1.0), 0.0).astype(np.float32)
    global_margin = _node_top2_margin(global_sim)
    global_margin_pair = 0.5 * (global_margin[:, None] + global_margin[None, :]) if n > 0 else np.zeros_like(global_sim)
    reciprocal_support = _reciprocal_support_matrix(global_sim, topk=int(reciprocal_topk))
    neighbor_overlap = _neighbor_overlap_matrix(global_sim, topk=max(5, int(reciprocal_topk)))
    if str(feature_normalization).strip().lower() == 'robust_quantile':
        global_strength_score = _quantile_unit_interval_matrix(global_strength)
        global_margin_score = _quantile_unit_interval_matrix(global_margin_pair)
        reciprocal_support_score = _quantile_unit_interval_matrix(reciprocal_support)
        local_strength_score = _quantile_unit_interval_matrix(local_strength, valid_mask=local_valid, fill_value=0.0)
    else:
        global_strength_score = np.asarray(global_strength, dtype=np.float32)
        global_margin_score = np.asarray(global_margin_pair, dtype=np.float32)
        reciprocal_support_score = np.asarray(reciprocal_support, dtype=np.float32)
        local_strength_score = np.asarray(local_strength, dtype=np.float32)
    weight_vec = np.asarray(
        [
            float(weight_global_strength),
            float(weight_global_margin),
            float(weight_reciprocal),
            float(weight_local),
        ],
        dtype=np.float32,
    )
    weight_sum = float(np.sum(np.clip(weight_vec, 0.0, None)))
    if weight_sum <= 1e-8:
        weight_vec = np.asarray([0.35, 0.25, 0.20, 0.20], dtype=np.float32)
        weight_sum = float(np.sum(weight_vec))
    weight_vec = weight_vec / weight_sum
    edge_confidence_manual = np.clip(
        float(weight_vec[0]) * global_strength_score
        + float(weight_vec[1]) * global_margin_score
        + float(weight_vec[2]) * reciprocal_support_score
        + float(weight_vec[3]) * local_strength_score,
        0.0,
        1.0,
    ).astype(np.float32)
    edge_confidence = edge_confidence_manual
    margin_gate = global_margin_pair >= max(0.14, float(graph_min_confidence) * 0.45)
    strong_margin_gate = global_margin_pair >= max(0.18, float(graph_min_confidence) * 0.65)
    strength_gate = global_strength >= max(0.62, float(graph_min_confidence) + 0.10)
    reciprocal_margin_gate = global_margin_pair >= max(0.06, float(graph_min_confidence) * 0.25)
    reciprocal_overlap_gate = neighbor_overlap >= 0.22
    local_gate = local_valid & (local_strength >= float(local_gate_threshold))
    overlap_gate = neighbor_overlap >= 0.30
    global_only_gate = strong_margin_gate & strength_gate & overlap_gate
    reciprocal_core_gate = reciprocal_overlap_gate & (reciprocal_support >= 0.12)
    pre_keep_mask = (
        (edge_confidence >= float(graph_min_confidence))
        & (reciprocal_core_gate | local_gate | global_only_gate)
    )
    np.fill_diagonal(pre_keep_mask, False)
    provisional_degree = pre_keep_mask.sum(axis=1).astype(np.int32) if n > 0 else np.zeros((0,), dtype=np.int32)
    if provisional_degree.size > 0:
        high_degree_threshold = int(max(8, np.ceil(np.percentile(provisional_degree.astype(np.float32), 90))))
    else:
        high_degree_threshold = 0
    high_degree_node = provisional_degree >= int(high_degree_threshold)
    safe_degree_pair = ~(high_degree_node[:, None] | high_degree_node[None, :]) if n > 0 else np.zeros_like(global_sim, dtype=bool)
    reciprocal_gate = reciprocal_core_gate & (local_gate | strong_margin_gate | safe_degree_pair)
    evidence_gate = reciprocal_gate | local_gate | global_only_gate
    reciprocal_only_gate = reciprocal_gate & ~local_gate & ~global_only_gate
    reciprocal_no_local_gate = reciprocal_only_gate & ~local_valid
    evidence_count = reciprocal_gate.astype(np.int32) + local_gate.astype(np.int32) + global_only_gate.astype(np.int32)
    high_degree_pair = high_degree_node[:, None] | high_degree_node[None, :] if n > 0 else np.zeros_like(global_sim, dtype=bool)
    pre_component_labels, pre_component_sizes = _component_labels_from_adjacency(pre_keep_mask)
    giant_component_ratio = float(max(pre_component_sizes) / max(1, n)) if pre_component_sizes.size > 0 else float('nan')
    giant_boundary_pair = np.zeros_like(global_sim, dtype=bool)
    weak_bridge_pair = np.zeros_like(global_sim, dtype=bool)
    bridge_penalty_pair = np.zeros_like(global_sim, dtype=bool)
    if (
        n > 1
        and float(bridge_suppression_giant_ratio) > 0.0
        and np.isfinite(giant_component_ratio)
        and giant_component_ratio >= float(bridge_suppression_giant_ratio)
    ):
        giant_label = int(np.argmax(pre_component_sizes))
        giant_nodes = pre_component_labels == giant_label
        giant_boundary_pair = giant_nodes[:, None] ^ giant_nodes[None, :]
        weak_bridge_pair = (
            giant_boundary_pair
            & ~local_gate
            & ~strong_margin_gate
            & (neighbor_overlap <= float(bridge_suppression_overlap_max))
            & (reciprocal_no_local_gate | (evidence_count < 2))
            & high_degree_pair
        )
        bridge_penalty_pair = weak_bridge_pair
    scorer_inputs: Dict[str, np.ndarray] = {
        'edge_confidence': edge_confidence_manual,
        'global_strength_score': global_strength_score,
        'global_margin_score': global_margin_score,
        'reciprocal_support_score': reciprocal_support_score,
        'local_strength_score': local_strength_score,
        'neighbor_overlap': neighbor_overlap,
        'local_valid': local_valid.astype(np.float32),
        'safe_degree_pair': safe_degree_pair.astype(np.float32),
    }
    if pair_aux_evidence is not None:
        for key, value in pair_aux_evidence.items():
            scorer_inputs[str(key)] = np.asarray(value, dtype=np.float32)
    edge_confidence, scorer_stats = _apply_linear_edge_scorer(
        scorer_inputs,
        learned_edge_scorer,
        blend=float(learned_edge_scorer_blend),
    )
    adaptive_alpha_ss = np.clip(float(base_alpha_ss) * (0.35 + edge_confidence), 0.0, 1.0).astype(np.float32)
    keep_threshold = (
        float(graph_min_confidence)
        + float(recip_only_threshold_bonus) * reciprocal_only_gate.astype(np.float32)
        + float(recip_no_local_threshold_bonus) * reciprocal_no_local_gate.astype(np.float32)
    ).astype(np.float32)
    if float(bridge_suppression_threshold_penalty) > 0.0:
        keep_threshold = (
            keep_threshold
            + float(bridge_suppression_threshold_penalty) * bridge_penalty_pair.astype(np.float32)
        ).astype(np.float32)
    keep_mask = (edge_confidence >= keep_threshold) & evidence_gate
    np.fill_diagonal(keep_mask, False)
    np.fill_diagonal(edge_confidence, 0.0)
    np.fill_diagonal(edge_confidence_manual, 0.0)
    np.fill_diagonal(adaptive_alpha_ss, 0.0)
    out = {
        'global_sim': global_sim,
        'local_sim': local_sim,
        'global_margin': global_margin.astype(np.float32),
        'global_margin_pair': global_margin_pair.astype(np.float32),
        'reciprocal_support': reciprocal_support.astype(np.float32),
        'neighbor_overlap': neighbor_overlap.astype(np.float32),
        'global_strength_score': global_strength_score.astype(np.float32),
        'global_margin_score': global_margin_score.astype(np.float32),
        'reciprocal_support_score': reciprocal_support_score.astype(np.float32),
        'local_strength_score': local_strength_score.astype(np.float32),
        'edge_confidence': edge_confidence,
        'edge_confidence_manual': edge_confidence_manual,
        'adaptive_alpha_ss': adaptive_alpha_ss,
        'keep_mask': keep_mask.astype(bool),
        'margin_gate': margin_gate.astype(bool),
        'strong_margin_gate': strong_margin_gate.astype(bool),
        'strength_gate': strength_gate.astype(bool),
        'reciprocal_margin_gate': reciprocal_margin_gate.astype(bool),
        'reciprocal_overlap_gate': reciprocal_overlap_gate.astype(bool),
        'reciprocal_core_gate': reciprocal_core_gate.astype(bool),
        'reciprocal_gate': reciprocal_gate.astype(bool),
        'reciprocal_only_gate': reciprocal_only_gate.astype(bool),
        'reciprocal_no_local_gate': reciprocal_no_local_gate.astype(bool),
        'local_gate': local_gate.astype(bool),
        'overlap_gate': overlap_gate.astype(bool),
        'global_only_gate': global_only_gate.astype(bool),
        'safe_degree_pair': safe_degree_pair.astype(bool),
        'high_degree_node': high_degree_node.astype(bool),
        'provisional_degree': provisional_degree.astype(np.int32),
        'high_degree_threshold': np.full((1,), float(high_degree_threshold), dtype=np.float32),
        'bridge_suppression_giant_ratio': np.asarray([float(bridge_suppression_giant_ratio)], dtype=np.float32),
        'bridge_suppression_threshold_penalty': np.asarray([float(bridge_suppression_threshold_penalty)], dtype=np.float32),
        'bridge_suppression_overlap_max': np.asarray([float(bridge_suppression_overlap_max)], dtype=np.float32),
        'provisional_giant_component_ratio': np.asarray([float(giant_component_ratio)], dtype=np.float32),
        'giant_boundary_pair': giant_boundary_pair.astype(bool),
        'weak_bridge_pair': weak_bridge_pair.astype(bool),
        'bridge_penalty_pair': bridge_penalty_pair.astype(bool),
        'edge_feature_normalization': np.asarray([0.0 if str(feature_normalization).strip().lower() == 'none' else 1.0], dtype=np.float32),
        'edge_weight_vector': weight_vec.astype(np.float32),
        'learned_edge_scorer_enabled': np.asarray([float(scorer_stats.get('enabled', 0.0))], dtype=np.float32),
        'learned_edge_scorer_blend': np.asarray([float(scorer_stats.get('blend', 0.0))], dtype=np.float32),
        'learned_edge_scorer_train_pairs': np.asarray([float(scorer_stats.get('train_pairs', 0.0))], dtype=np.float32),
        'learned_edge_scorer_train_positive_rate': np.asarray([float(scorer_stats.get('train_positive_rate', float('nan')))], dtype=np.float32),
        'recip_only_threshold_bonus': np.asarray([float(recip_only_threshold_bonus)], dtype=np.float32),
        'local_valid': local_valid.astype(bool),
    }
    if pair_aux_evidence is not None:
        for key, value in pair_aux_evidence.items():
            out[str(key)] = np.asarray(value, dtype=np.float32)
    return out


def fuse_similarity_with_edge_gating(
    edge_evidence: Mapping[str, np.ndarray],
) -> np.ndarray:
    global_sim = np.asarray(edge_evidence['global_sim'], dtype=np.float32)
    local_sim = np.asarray(edge_evidence['local_sim'], dtype=np.float32)
    keep_mask = np.asarray(edge_evidence['keep_mask'], dtype=bool)
    adaptive_alpha_ss = np.asarray(edge_evidence['adaptive_alpha_ss'], dtype=np.float32)
    global_strength = np.clip((global_sim + 1.0) * 0.5, 0.0, 1.0)
    local_strength = np.clip((local_sim + 1.0) * 0.5, 0.0, 1.0)
    fused_strength = ((1.0 - adaptive_alpha_ss) * global_strength) + (adaptive_alpha_ss * np.where(local_strength > 0.0, local_strength, global_strength))
    fused = np.full_like(global_sim, -1.0, dtype=np.float32)
    fused[keep_mask] = np.clip(2.0 * fused_strength[keep_mask] - 1.0, -1.0, 1.0).astype(np.float32)
    np.fill_diagonal(fused, 1.0)
    return fused


def _compute_ari_structure_diagnostics(gt_labels: np.ndarray, pred_labels: np.ndarray) -> Dict[str, float]:
    if gt_labels.size == 0 or pred_labels.size == 0:
        return {
            'split_rate': float('nan'),
            'merge_rate': float('nan'),
            'singleton_ratio': float('nan'),
            'singleton_cluster_ratio': float('nan'),
        }
    gt_unique = np.unique(gt_labels)
    pred_unique = np.unique(pred_labels)
    gt_splits = []
    for gt in gt_unique.tolist():
        mask = gt_labels == int(gt)
        gt_splits.append(max(0, len(np.unique(pred_labels[mask])) - 1))
    pred_merges = []
    pred_sizes = []
    for pred in pred_unique.tolist():
        mask = pred_labels == int(pred)
        pred_sizes.append(int(np.sum(mask)))
        pred_merges.append(max(0, len(np.unique(gt_labels[mask])) - 1))
    pred_sizes_arr = np.asarray(pred_sizes, dtype=np.int32)
    singleton_cluster_ratio = float(np.mean(pred_sizes_arr == 1)) if pred_sizes else float('nan')
    singleton_ratio = float(np.sum(pred_sizes_arr == 1) / max(1, pred_labels.size)) if pred_sizes else float('nan')
    return {
        'split_rate': float(np.mean(gt_splits)) if gt_splits else float('nan'),
        'merge_rate': float(np.mean(pred_merges)) if pred_merges else float('nan'),
        'singleton_ratio': singleton_ratio,
        'singleton_cluster_ratio': singleton_cluster_ratio,
    }


def _compute_cluster_size_summary(pred_labels: np.ndarray) -> Dict[str, float]:
    if pred_labels.size == 0:
        return {
            'cluster_count': 0,
            'cluster_size_p10': float('nan'),
            'cluster_size_p50': float('nan'),
            'cluster_size_p90': float('nan'),
            'largest_cluster_ratio': float('nan'),
            'largest_clusters_topk': '',
        }
    _, counts = np.unique(pred_labels, return_counts=True)
    counts = np.asarray(counts, dtype=np.int32)
    top_sizes = sorted((int(x) for x in counts.tolist()), reverse=True)[:5]
    return {
        'cluster_count': int(len(counts)),
        'cluster_size_p10': _safe_percentile(counts.astype(np.float32), 10),
        'cluster_size_p50': _safe_percentile(counts.astype(np.float32), 50),
        'cluster_size_p90': _safe_percentile(counts.astype(np.float32), 90),
        'largest_cluster_ratio': float(np.max(counts) / max(1, pred_labels.size)),
        'largest_clusters_topk': ','.join(str(x) for x in top_sizes),
    }


def _display_cluster_backend_name(backend: str) -> str:
    backend = str(backend)
    if backend == 'hclust':
        return 'hclust(single_link_approx)'
    if backend == 'louvain':
        return 'louvain(weighted_graph)'
    if backend == 'leiden':
        return 'leiden(weighted_graph_fallback=louvain)'
    return backend


def _discovery_selection_key(metrics: Mapping[str, Any], args) -> Tuple[float, ...]:
    largest_ratio = float(metrics.get('largest_cluster_ratio', float('nan')))
    giant_ratio = float(metrics.get('giant_component_ratio', float('nan')))
    merge_rate = float(metrics.get('merge_rate', float('nan')))
    split_rate = float(metrics.get('split_rate', float('nan')))
    ari_all = float(metrics.get('ari_all', float('nan')))
    ari_residual = float(metrics.get('ari_residual', float('nan')))
    return (
        float(largest_ratio <= float(args.discovery_max_largest_cluster_ratio)),
        float(giant_ratio <= float(args.discovery_max_giant_component_ratio)),
        ari_all if not np.isnan(ari_all) else float('-inf'),
        -giant_ratio if not np.isnan(giant_ratio) else float('-inf'),
        -merge_rate if not np.isnan(merge_rate) else float('-inf'),
        -largest_ratio if not np.isnan(largest_ratio) else float('-inf'),
        -split_rate if not np.isnan(split_rate) else float('-inf'),
        ari_residual if not np.isnan(ari_residual) else float('-inf'),
    )


def _threshold_graph_debug(sim_ss: np.ndarray, threshold: float) -> Dict[str, float]:
    sim = np.asarray(sim_ss, dtype=np.float32)
    n = int(sim.shape[0])
    if n == 0:
        return {
            'threshold_edge_ratio': 0.0,
            'threshold_degree_p50': float('nan'),
            'threshold_degree_p90': float('nan'),
            'threshold_isolated_ratio': float('nan'),
            'threshold_component_count': 0.0,
            'giant_component_ratio': float('nan'),
        }
    adjacency = np.asarray(sim >= float(threshold), dtype=bool)
    np.fill_diagonal(adjacency, False)
    degrees = adjacency.sum(axis=1).astype(np.float32)
    edge_ratio = float(adjacency.sum() / max(1, n * max(1, n - 1)))
    labels = -np.ones((n,), dtype=np.int32)
    component_sizes: List[int] = []
    current = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        stack = [int(start)]
        labels[start] = current
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            neighbors = np.where(adjacency[node])[0]
            for neigh in neighbors.tolist():
                if labels[int(neigh)] >= 0:
                    continue
                labels[int(neigh)] = current
                stack.append(int(neigh))
        component_sizes.append(size)
        current += 1
    return {
        'threshold_edge_ratio': edge_ratio,
        'threshold_degree_p50': _safe_percentile(degrees, 50),
        'threshold_degree_p90': _safe_percentile(degrees, 90),
        'threshold_isolated_ratio': float(np.mean(degrees == 0.0)),
        'threshold_component_count': float(len(component_sizes)),
        'giant_component_ratio': float(max(component_sizes) / max(1, n)) if component_sizes else float('nan'),
    }


def _component_labels_from_adjacency(adjacency: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    adj = np.asarray(adjacency, dtype=bool)
    n = int(adj.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    work = np.array(adj, copy=True)
    np.fill_diagonal(work, False)
    labels = -np.ones((n,), dtype=np.int32)
    component_sizes: List[int] = []
    current = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        stack = [int(start)]
        labels[start] = current
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            neighbors = np.where(work[node])[0]
            for neigh in neighbors.tolist():
                if labels[int(neigh)] >= 0:
                    continue
                labels[int(neigh)] = current
                stack.append(int(neigh))
        component_sizes.append(size)
        current += 1
    return labels, np.asarray(component_sizes, dtype=np.int32)


def _threshold_component_labels(sim_ss: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    sim = np.asarray(sim_ss, dtype=np.float32)
    n = int(sim.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    adjacency = np.asarray(sim >= float(threshold), dtype=bool)
    np.fill_diagonal(adjacency, False)
    labels = -np.ones((n,), dtype=np.int32)
    component_sizes: List[int] = []
    current = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        stack = [int(start)]
        labels[start] = current
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            neighbors = np.where(adjacency[node])[0]
            for neigh in neighbors.tolist():
                if labels[int(neigh)] >= 0:
                    continue
                labels[int(neigh)] = current
                stack.append(int(neigh))
        component_sizes.append(size)
        current += 1
    return labels, np.asarray(component_sizes, dtype=np.int32)


def _edge_debug_metrics(
    edge_evidence: Mapping[str, np.ndarray],
    ss_rerank_stats: Optional[Any],
    sim_ss: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    keep_mask = np.asarray(edge_evidence['keep_mask'], dtype=bool)
    local_valid = np.asarray(edge_evidence['local_valid'], dtype=bool)
    local_sim = np.asarray(edge_evidence['local_sim'], dtype=np.float32)
    reciprocal_support = np.asarray(edge_evidence['reciprocal_support'], dtype=np.float32)
    neighbor_overlap = np.asarray(edge_evidence['neighbor_overlap'], dtype=np.float32)
    feature_normalization = 'robust_quantile' if float(np.asarray(edge_evidence.get('edge_feature_normalization', np.asarray([0.0], dtype=np.float32))).reshape(-1)[0]) > 0.5 else 'none'
    edge_weight_vector = np.asarray(edge_evidence.get('edge_weight_vector', np.asarray([0.35, 0.25, 0.20, 0.20], dtype=np.float32)), dtype=np.float32).reshape(-1)
    learned_edge_scorer_enabled = float(np.asarray(edge_evidence.get('learned_edge_scorer_enabled', np.asarray([0.0], dtype=np.float32))).reshape(-1)[0])
    learned_edge_scorer_blend = float(np.asarray(edge_evidence.get('learned_edge_scorer_blend', np.asarray([0.0], dtype=np.float32))).reshape(-1)[0])
    learned_edge_scorer_train_pairs = float(np.asarray(edge_evidence.get('learned_edge_scorer_train_pairs', np.asarray([0.0], dtype=np.float32))).reshape(-1)[0])
    learned_edge_scorer_train_positive_rate = float(np.asarray(edge_evidence.get('learned_edge_scorer_train_positive_rate', np.asarray([float('nan')], dtype=np.float32))).reshape(-1)[0])
    margin_gate = np.asarray(edge_evidence['margin_gate'], dtype=bool)
    strong_margin_gate = np.asarray(edge_evidence['strong_margin_gate'], dtype=bool)
    strength_gate = np.asarray(edge_evidence['strength_gate'], dtype=bool)
    reciprocal_margin_gate = np.asarray(edge_evidence['reciprocal_margin_gate'], dtype=bool)
    reciprocal_overlap_gate = np.asarray(edge_evidence['reciprocal_overlap_gate'], dtype=bool)
    reciprocal_core_gate = np.asarray(edge_evidence['reciprocal_core_gate'], dtype=bool)
    reciprocal_gate = np.asarray(edge_evidence['reciprocal_gate'], dtype=bool)
    reciprocal_no_local_gate = np.asarray(edge_evidence.get('reciprocal_no_local_gate', np.zeros_like(keep_mask, dtype=bool)), dtype=bool)
    local_gate = np.asarray(edge_evidence['local_gate'], dtype=bool)
    overlap_gate = np.asarray(edge_evidence['overlap_gate'], dtype=bool)
    global_only_gate = np.asarray(edge_evidence['global_only_gate'], dtype=bool)
    pair_verifier_score = np.asarray(edge_evidence.get('pair_verifier_score', np.zeros_like(np.asarray(edge_evidence['edge_confidence'], dtype=np.float32))), dtype=np.float32)
    pair_verifier_candidate = np.asarray(edge_evidence.get('pair_verifier_candidate', np.zeros_like(keep_mask, dtype=np.float32)), dtype=np.float32) > 0.0
    safe_degree_pair = np.asarray(edge_evidence['safe_degree_pair'], dtype=bool)
    high_degree_node = np.asarray(edge_evidence['high_degree_node'], dtype=bool)
    provisional_degree = np.asarray(edge_evidence['provisional_degree'], dtype=np.int32)
    high_degree_threshold = float(np.asarray(edge_evidence['high_degree_threshold'], dtype=np.float32).reshape(-1)[0]) if 'high_degree_threshold' in edge_evidence else float('nan')
    bridge_suppression_giant_ratio = float(np.asarray(edge_evidence.get('bridge_suppression_giant_ratio', np.asarray([0.0], dtype=np.float32))).reshape(-1)[0])
    bridge_suppression_threshold_penalty = float(np.asarray(edge_evidence.get('bridge_suppression_threshold_penalty', np.asarray([0.0], dtype=np.float32))).reshape(-1)[0])
    bridge_suppression_overlap_max = float(np.asarray(edge_evidence.get('bridge_suppression_overlap_max', np.asarray([float('nan')], dtype=np.float32))).reshape(-1)[0])
    provisional_giant_component_ratio = float(np.asarray(edge_evidence.get('provisional_giant_component_ratio', np.asarray([float('nan')], dtype=np.float32))).reshape(-1)[0])
    weak_bridge_pair = np.asarray(edge_evidence.get('weak_bridge_pair', np.zeros_like(keep_mask, dtype=bool)), dtype=bool)
    bridge_penalty_pair = np.asarray(edge_evidence.get('bridge_penalty_pair', np.zeros_like(keep_mask, dtype=bool)), dtype=bool)
    giant_boundary_pair_pre = np.asarray(edge_evidence.get('giant_boundary_pair', np.zeros_like(keep_mask, dtype=bool)), dtype=bool)
    tri_mask = np.triu(np.ones_like(keep_mask, dtype=bool), k=1)
    kept_upper = keep_mask & tri_mask
    kept_count = int(np.count_nonzero(kept_upper))
    local_positive = local_valid & (local_sim > 0.0)
    evidence_count = global_only_gate.astype(np.int32) + reciprocal_gate.astype(np.int32) + local_gate.astype(np.int32)
    high_degree_pair = (high_degree_node[:, None] | high_degree_node[None, :]) & tri_mask

    def _ratio(mask: np.ndarray, denom_mask: Optional[np.ndarray] = None) -> float:
        mask_bool = np.asarray(mask, dtype=bool)
        if denom_mask is None:
            denom = int(np.count_nonzero(tri_mask))
            return float(np.count_nonzero(mask_bool & tri_mask) / max(1, denom))
        denom = int(np.count_nonzero(np.asarray(denom_mask, dtype=bool)))
        return float(np.count_nonzero(mask_bool & np.asarray(denom_mask, dtype=bool)) / max(1, denom))

    threshold_debug = _threshold_graph_debug(sim_ss, threshold=threshold)
    comp_labels, comp_sizes = _threshold_component_labels(sim_ss, threshold=threshold)
    giant_pair_mask = np.zeros_like(tri_mask, dtype=bool)
    boundary_pair_mask = np.zeros_like(tri_mask, dtype=bool)
    if comp_sizes.size > 0:
        giant_label = int(np.argmax(comp_sizes))
        giant_nodes = comp_labels == giant_label
        giant_pair_mask = (giant_nodes[:, None] & giant_nodes[None, :]) & tri_mask
        boundary_pair_mask = ((giant_nodes[:, None] ^ giant_nodes[None, :]) & tri_mask)

    giant_kept = kept_upper & giant_pair_mask
    boundary_kept = kept_upper & boundary_pair_mask
    metrics = {
        'edge_keep_ratio': float(np.mean(keep_mask)) if keep_mask.size > 0 else 0.0,
        'high_confidence_edge_ratio': float(np.mean(np.asarray(edge_evidence['edge_confidence'], dtype=np.float32) >= 0.60)) if np.asarray(edge_evidence['edge_confidence']).size > 0 else 0.0,
        'edge_feature_normalization_mode': str(feature_normalization),
        'edge_weight_global_strength': float(edge_weight_vector[0]) if edge_weight_vector.size > 0 else float('nan'),
        'edge_weight_global_margin': float(edge_weight_vector[1]) if edge_weight_vector.size > 1 else float('nan'),
        'edge_weight_reciprocal': float(edge_weight_vector[2]) if edge_weight_vector.size > 2 else float('nan'),
        'edge_weight_local': float(edge_weight_vector[3]) if edge_weight_vector.size > 3 else float('nan'),
        'learned_edge_scorer_enabled': float(learned_edge_scorer_enabled),
        'learned_edge_scorer_blend': float(learned_edge_scorer_blend),
        'learned_edge_scorer_train_pairs': float(learned_edge_scorer_train_pairs),
        'learned_edge_scorer_train_positive_rate': float(learned_edge_scorer_train_positive_rate),
        'mean_adaptive_alpha_ss': float(np.mean(np.asarray(edge_evidence['adaptive_alpha_ss'], dtype=np.float32)[keep_mask])) if np.any(keep_mask) else 0.0,
        'local_supported_edge_ratio': float(np.mean(local_valid)) if local_valid.size > 0 else 0.0,
        'local_nonzero_ratio': float(np.mean(local_valid)) if local_valid.size > 0 else 0.0,
        'local_evaluated_ratio': float(np.mean(local_valid)) if local_valid.size > 0 else 0.0,
        'local_positive_ratio_all': float(np.mean(local_positive)) if local_positive.size > 0 else 0.0,
        'local_positive_ratio_eval': float(np.mean(local_sim[local_valid] > 0.0)) if np.any(local_valid) else 0.0,
        'margin_gate_ratio': float(np.mean(margin_gate)) if margin_gate.size > 0 else 0.0,
        'strong_margin_gate_ratio': float(np.mean(strong_margin_gate)) if strong_margin_gate.size > 0 else 0.0,
        'strength_gate_ratio': float(np.mean(strength_gate)) if strength_gate.size > 0 else 0.0,
        'reciprocal_margin_gate_ratio': float(np.mean(reciprocal_margin_gate)) if reciprocal_margin_gate.size > 0 else 0.0,
        'reciprocal_overlap_gate_ratio': float(np.mean(reciprocal_overlap_gate)) if reciprocal_overlap_gate.size > 0 else 0.0,
        'reciprocal_core_gate_ratio': float(np.mean(reciprocal_core_gate)) if reciprocal_core_gate.size > 0 else 0.0,
        'safe_degree_pair_ratio': float(np.mean(safe_degree_pair)) if safe_degree_pair.size > 0 else 0.0,
        'high_degree_node_ratio': float(np.mean(high_degree_node)) if high_degree_node.size > 0 else 0.0,
        'high_degree_threshold': float(high_degree_threshold),
        'bridge_suppression_giant_ratio': float(bridge_suppression_giant_ratio),
        'bridge_suppression_threshold_penalty': float(bridge_suppression_threshold_penalty),
        'bridge_suppression_overlap_max': float(bridge_suppression_overlap_max),
        'provisional_giant_component_ratio': float(provisional_giant_component_ratio),
        'weak_bridge_pair_ratio': _ratio(weak_bridge_pair),
        'bridge_penalty_pair_ratio': _ratio(bridge_penalty_pair),
        'giant_boundary_pair_pre_ratio': _ratio(giant_boundary_pair_pre),
        'reciprocal_gate_ratio': float(np.mean(reciprocal_gate)) if reciprocal_gate.size > 0 else 0.0,
        'local_gate_ratio': float(np.mean(local_gate)) if local_gate.size > 0 else 0.0,
        'overlap_gate_ratio': float(np.mean(overlap_gate)) if overlap_gate.size > 0 else 0.0,
        'global_only_gate_ratio': float(np.mean(global_only_gate)) if global_only_gate.size > 0 else 0.0,
        'pair_verifier_candidate_ratio': float(np.mean(pair_verifier_candidate)) if pair_verifier_candidate.size > 0 else 0.0,
        'pair_verifier_score_p50': _safe_percentile(pair_verifier_score[pair_verifier_candidate], 50) if np.any(pair_verifier_candidate) else float('nan'),
        'pair_verifier_score_p90': _safe_percentile(pair_verifier_score[pair_verifier_candidate], 90) if np.any(pair_verifier_candidate) else float('nan'),
        'reciprocal_nonzero_ratio': float(np.mean(reciprocal_support > 0.0)) if reciprocal_support.size > 0 else 0.0,
        'reciprocal_pair_count': float(np.count_nonzero(np.triu(reciprocal_support > 0.0, k=1))) if reciprocal_support.size > 0 else 0.0,
        'kept_reciprocal_ratio': _ratio(reciprocal_support > 0.0, kept_upper) if kept_count > 0 else 0.0,
        'kept_recip_no_local_ratio': _ratio(reciprocal_no_local_gate, kept_upper) if kept_count > 0 else 0.0,
        'kept_local_ratio': _ratio(local_gate, kept_upper) if kept_count > 0 else 0.0,
        'kept_global_only_ratio': _ratio(global_only_gate, kept_upper) if kept_count > 0 else 0.0,
        'kept_overlap_ratio': _ratio(overlap_gate, kept_upper) if kept_count > 0 else 0.0,
        'kept_multi_evidence_ratio': _ratio(evidence_count >= 2, kept_upper) if kept_count > 0 else 0.0,
        'local_score_p50': _safe_percentile(local_sim[local_valid], 50) if np.any(local_valid) else float('nan'),
        'local_score_p90': _safe_percentile(local_sim[local_valid], 90) if np.any(local_valid) else float('nan'),
        'local_score_max': float(np.max(local_sim[local_valid])) if np.any(local_valid) else float('nan'),
        'local_raw_p50': float(getattr(ss_rerank_stats, 'sample_sample_local_raw_p50', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_raw_p90': float(getattr(ss_rerank_stats, 'sample_sample_local_raw_p90', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_raw_max': float(getattr(ss_rerank_stats, 'sample_sample_local_raw_max', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_raw_gt_050_ratio': float(getattr(ss_rerank_stats, 'sample_sample_local_raw_gt_050_ratio', 0.0)) if ss_rerank_stats is not None else 0.0,
        'local_raw_gt_055_ratio': float(getattr(ss_rerank_stats, 'sample_sample_local_raw_gt_055_ratio', 0.0)) if ss_rerank_stats is not None else 0.0,
        'local_raw_gt_060_ratio': float(getattr(ss_rerank_stats, 'sample_sample_local_raw_gt_060_ratio', 0.0)) if ss_rerank_stats is not None else 0.0,
        'local_match_count_norm_p50': float(getattr(ss_rerank_stats, 'sample_sample_match_count_norm_p50', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_match_count_norm_p90': float(getattr(ss_rerank_stats, 'sample_sample_match_count_norm_p90', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_match_count_norm_max': float(getattr(ss_rerank_stats, 'sample_sample_match_count_norm_max', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_match_conf_p50': float(getattr(ss_rerank_stats, 'sample_sample_match_conf_p50', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_match_conf_p90': float(getattr(ss_rerank_stats, 'sample_sample_match_conf_p90', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_match_conf_max': float(getattr(ss_rerank_stats, 'sample_sample_match_conf_max', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_ransac_inlier_p50': float(getattr(ss_rerank_stats, 'sample_sample_ransac_inlier_p50', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_ransac_inlier_p90': float(getattr(ss_rerank_stats, 'sample_sample_ransac_inlier_p90', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'local_ransac_inlier_max': float(getattr(ss_rerank_stats, 'sample_sample_ransac_inlier_max', float('nan'))) if ss_rerank_stats is not None else float('nan'),
        'kept_degree_p50': _safe_percentile(keep_mask.sum(axis=1).astype(np.float32), 50) if keep_mask.size > 0 else float('nan'),
        'kept_degree_p90': _safe_percentile(keep_mask.sum(axis=1).astype(np.float32), 90) if keep_mask.size > 0 else float('nan'),
        'prekeep_degree_p50': _safe_percentile(provisional_degree.astype(np.float32), 50) if provisional_degree.size > 0 else float('nan'),
        'prekeep_degree_p90': _safe_percentile(provisional_degree.astype(np.float32), 90) if provisional_degree.size > 0 else float('nan'),
        'isolated_keep_ratio': float(np.mean(keep_mask.sum(axis=1) == 0)) if keep_mask.size > 0 else float('nan'),
        'neighbor_overlap_p50': _safe_percentile(neighbor_overlap[kept_upper], 50) if kept_count > 0 else float('nan'),
        'neighbor_overlap_p90': _safe_percentile(neighbor_overlap[kept_upper], 90) if kept_count > 0 else float('nan'),
        'global_margin_p50': _safe_percentile(np.asarray(edge_evidence['global_margin'], dtype=np.float32), 50),
        'global_margin_p90': _safe_percentile(np.asarray(edge_evidence['global_margin'], dtype=np.float32), 90),
        'reciprocal_support_p50': _safe_percentile(reciprocal_support[keep_mask], 50) if np.any(keep_mask) else float('nan'),
        'reciprocal_support_p90': _safe_percentile(reciprocal_support[keep_mask], 90) if np.any(keep_mask) else float('nan'),
        'giant_keep_edge_ratio': _ratio(giant_kept, kept_upper) if kept_count > 0 else 0.0,
        'giant_global_only_ratio': _ratio(global_only_gate & giant_pair_mask, giant_kept) if np.any(giant_kept) else 0.0,
        'giant_local_ratio': _ratio(local_gate & giant_pair_mask, giant_kept) if np.any(giant_kept) else 0.0,
        'giant_reciprocal_ratio': _ratio((reciprocal_support > 0.0) & giant_pair_mask, giant_kept) if np.any(giant_kept) else 0.0,
        'giant_multi_evidence_ratio': _ratio((evidence_count >= 2) & giant_pair_mask, giant_kept) if np.any(giant_kept) else 0.0,
        'kept_high_degree_pair_ratio': _ratio(high_degree_pair, kept_upper) if kept_count > 0 else 0.0,
        'boundary_keep_edge_ratio': _ratio(boundary_kept, kept_upper) if kept_count > 0 else 0.0,
        'boundary_global_only_ratio': _ratio(global_only_gate & boundary_pair_mask, boundary_kept) if np.any(boundary_kept) else 0.0,
        'boundary_local_ratio': _ratio(local_gate & boundary_pair_mask, boundary_kept) if np.any(boundary_kept) else 0.0,
        'boundary_reciprocal_ratio': _ratio((reciprocal_support > 0.0) & boundary_pair_mask, boundary_kept) if np.any(boundary_kept) else 0.0,
        'boundary_recip_no_local_ratio': _ratio(reciprocal_no_local_gate & boundary_pair_mask, boundary_kept) if np.any(boundary_kept) else 0.0,
        'boundary_multi_evidence_ratio': _ratio((evidence_count >= 2) & boundary_pair_mask, boundary_kept) if np.any(boundary_kept) else 0.0,
    }
    metrics.update(threshold_debug)
    return metrics


def split_train_cluster_val(
    ds,
    val_frac: float,
    seed: int = 42,
    cap_per_identity: int = 32,
    min_per_identity: int = 12,
):
    ids = ds.metadata['identity'].fillna('').astype(str)
    uniques = ids.unique().tolist()
    if len(uniques) <= 1:
        return ds, None, {}
    counts = ids.value_counts()
    total_samples = int(len(ds))
    total_ids = int(len(uniques))
    target_samples = max(1, int(round(total_samples * float(val_frac))))
    raw_target_ids = max(4, int(round(total_ids * float(val_frac))))
    raw_target_ids = min(max(2, total_ids - 1), raw_target_ids)
    target_per_id = float(target_samples / max(1, raw_target_ids))
    cap = int(np.clip(round(target_per_id), max(8, int(min_per_identity)), max(8, int(cap_per_identity))))
    target_ids = int(np.clip(round(target_samples / max(1, cap)), 4, max(2, total_ids - 1)))
    min_keep = max(2, min(int(min_per_identity), int(cap)))
    rng = np.random.default_rng(int(seed))
    id_items = [(str(identity), int(count)) for identity, count in counts.items()]

    def _priority(item: Tuple[str, int]) -> Tuple[float, float, float, float]:
        _, count = item
        count_f = float(count)
        retained = float(min(int(count), int(cap)))
        oversize_penalty = max(0.0, count_f - float(cap)) * 0.30
        undersize_penalty = max(0.0, float(min_keep) - count_f) * 3.0
        return (
            oversize_penalty + undersize_penalty + abs(retained - float(cap)),
            abs(retained - float(cap)),
            abs(count_f - target_per_id),
            rng.random(),
        )

    eligible = [item for item in id_items if int(item[1]) >= int(min_keep)]
    if len(eligible) < 2:
        eligible = list(id_items)

    def _bucket(count: int) -> str:
        if count <= 1:
            return "1"
        if count == 2:
            return "2"
        if count <= 4:
            return "3_4"
        if count <= 8:
            return "5_8"
        if count <= 16:
            return "9_16"
        return "17p"

    bucketed: Dict[str, List[Tuple[str, int]]] = {}
    for item in eligible:
        bucketed.setdefault(_bucket(int(item[1])), []).append(item)

    total_eligible = max(1, len(eligible))
    bucket_targets: Dict[str, int] = {}
    remaining = int(target_ids)
    for bucket_name, items in sorted(bucketed.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        raw = int(round(target_ids * (len(items) / total_eligible)))
        quota = max(1 if len(items) > 0 and remaining > 0 else 0, raw)
        quota = min(quota, len(items), remaining)
        bucket_targets[bucket_name] = int(quota)
        remaining -= int(quota)
    if remaining > 0:
        for bucket_name in sorted(bucketed.keys(), key=lambda b: (-len(bucketed[b]), b)):
            if remaining <= 0:
                break
            room = len(bucketed[bucket_name]) - bucket_targets.get(bucket_name, 0)
            if room <= 0:
                continue
            add = min(room, remaining)
            bucket_targets[bucket_name] = bucket_targets.get(bucket_name, 0) + int(add)
            remaining -= int(add)

    val_ids: List[str] = []
    for bucket_name, items in bucketed.items():
        quota = int(bucket_targets.get(bucket_name, 0))
        if quota <= 0:
            continue
        chosen = sorted(items, key=_priority)[:quota]
        val_ids.extend([str(identity) for identity, _ in chosen])

    if len(val_ids) < target_ids:
        leftover = [item for item in sorted(eligible, key=_priority) if str(item[0]) not in set(val_ids)]
        val_ids.extend([str(identity) for identity, _ in leftover[: max(0, target_ids - len(val_ids))]])
    if not val_ids:
        fallback = sorted(id_items, key=_priority)
        val_ids = [str(fallback[0][0])]

    heldout_id_set = set(val_ids)
    train_indices = np.where(~ids.isin(heldout_id_set))[0]
    val_indices: List[int] = []
    dropped_heldout_samples = 0
    for identity in val_ids:
        identity_idx = np.where(ids.to_numpy() == str(identity))[0].tolist()
        rng.shuffle(identity_idx)
        keep_n = min(len(identity_idx), int(cap))
        val_indices.extend(identity_idx[:keep_n])
        dropped_heldout_samples += max(0, len(identity_idx) - keep_n)

    train_ds = ds.get_subset(train_indices)
    val_ds = ds.get_subset(sorted(int(i) for i in val_indices))
    if len(train_ds) == 0 or len(val_ds) == 0:
        return ds, None, {}
    split_info = {
        'target_samples': int(target_samples),
        'target_ids': int(target_ids),
        'target_per_id': float(target_per_id),
        'cap_per_identity': int(cap),
        'min_per_identity': int(min_keep),
        'dropped_heldout_samples': int(dropped_heldout_samples),
    }
    return train_ds, val_ds, split_info


def _summarize_identity_sizes(ds) -> Dict[str, Any]:
    metadata = getattr(ds, 'metadata', None)
    if metadata is None or len(metadata) == 0:
        return {
            'sample_count': 0,
            'identity_count': 0,
            'size_p10': float('nan'),
            'size_p50': float('nan'),
            'size_p90': float('nan'),
            'size_max': 0,
            'largest_identities': '',
            'bucket_1': 0,
            'bucket_2': 0,
            'bucket_3_4': 0,
            'bucket_5_8': 0,
            'bucket_9p': 0,
        }
    counts = metadata['identity'].fillna('').astype(str).value_counts()
    values = counts.to_numpy(dtype=np.int32)
    top_items = counts.head(10).tolist()
    return {
        'sample_count': int(len(metadata)),
        'identity_count': int(len(counts)),
        'size_p10': _safe_percentile(values.astype(np.float32), 10),
        'size_p50': _safe_percentile(values.astype(np.float32), 50),
        'size_p90': _safe_percentile(values.astype(np.float32), 90),
        'size_max': int(values.max()) if values.size > 0 else 0,
        'largest_identities': ','.join(str(int(v)) for v in top_items),
        'identity_sizes': ','.join(str(int(v)) for v in counts.tolist()),
        'bucket_1': int(np.sum(values == 1)),
        'bucket_2': int(np.sum(values == 2)),
        'bucket_3_4': int(np.sum((values >= 3) & (values <= 4))),
        'bucket_5_8': int(np.sum((values >= 5) & (values <= 8))),
        'bucket_9p': int(np.sum(values >= 9)),
    }


def _resolve_dataset_image_path(root: str, raw_path: Any) -> str:
    value = '' if raw_path is None else str(raw_path)
    if not value:
        return ''
    if os.path.isabs(value) and os.path.exists(value):
        return value
    candidates = [
        value,
        os.path.join(str(root), value),
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    return candidates[-1]


def _export_large_test_clusters(
    *,
    args,
    dataset_name: str,
    metadata,
    cluster_labels: np.ndarray,
) -> Optional[str]:
    if not bool(getattr(args, 'export_large_clusters', True)):
        return None
    if metadata is None or len(metadata) == 0:
        return None
    labels = np.asarray(cluster_labels, dtype=int)
    if labels.size == 0:
        return None
    min_size = max(2, int(getattr(args, 'export_large_cluster_min_size', 20)))
    topk = max(1, int(getattr(args, 'export_large_cluster_topk', 20)))
    copy_images = bool(getattr(args, 'export_large_cluster_copy_images', True))
    unique_labels, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    selected: List[Tuple[int, int]] = []
    for order_idx in order.tolist():
        label = int(unique_labels[int(order_idx)])
        count = int(counts[int(order_idx)])
        if count < min_size:
            continue
        selected.append((label, count))
        if len(selected) >= topk:
            break
    if not selected:
        return None

    image_col = 'image_id' if 'image_id' in metadata.columns else ('path' if 'path' in metadata.columns else 'image_path')
    path_col = 'path' if 'path' in metadata.columns else ('image_path' if 'image_path' in metadata.columns else image_col)
    export_dir = os.path.join(str(getattr(args, 'out_dir', '.')), str(dataset_name), 'test_large_clusters')
    os.makedirs(export_dir, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    unresolved_total = 0
    for rank, (label, count) in enumerate(selected, start=1):
        member_idx = np.where(labels == int(label))[0]
        cluster_dir = os.path.join(export_dir, f'rank_{rank:03d}_cluster_{int(label):04d}_n{int(count):03d}')
        os.makedirs(cluster_dir, exist_ok=True)
        manifest_rows: List[Dict[str, Any]] = []
        unresolved_rows: List[Dict[str, Any]] = []
        for local_idx, ds_idx in enumerate(member_idx.tolist(), start=1):
            row = metadata.iloc[int(ds_idx)]
            image_id = row.get(image_col)
            raw_path = row.get(path_col)
            resolved_path = _resolve_dataset_image_path(str(getattr(args, 'root', '.')), raw_path)
            file_name = os.path.basename(str(resolved_path)) if resolved_path else f'image_{local_idx:04d}.jpg'
            dst_name = f'{local_idx:04d}_{str(image_id) if image_id is not None else os.path.splitext(file_name)[0]}{os.path.splitext(file_name)[1]}'
            dst_path = os.path.join(cluster_dir, dst_name)
            copied = False
            if copy_images and resolved_path and os.path.exists(resolved_path):
                try:
                    if not os.path.exists(dst_path):
                        os.link(resolved_path, dst_path)
                    copied = True
                except Exception:
                    try:
                        shutil.copy2(resolved_path, dst_path)
                        copied = True
                    except Exception:
                        copied = False
            if copy_images and not copied:
                unresolved_rows.append(
                    {
                        'image_id': image_id,
                        'raw_path': raw_path,
                        'resolved_path': resolved_path,
                    }
                )
            manifest_rows.append(
                {
                    'rank': int(rank),
                    'cluster': int(label),
                    'cluster_size': int(count),
                    'image_id': image_id,
                    'raw_path': raw_path,
                    'resolved_path': resolved_path,
                    'copied': bool(copied),
                    'export_name': dst_name if copied else '',
                }
            )
        import pandas as pd

        pd.DataFrame(manifest_rows).to_csv(os.path.join(cluster_dir, 'manifest.csv'), index=False)
        if unresolved_rows:
            unresolved_total += len(unresolved_rows)
            pd.DataFrame(unresolved_rows).to_csv(os.path.join(cluster_dir, 'missing_files.csv'), index=False)
        summary_rows.append(
            {
                'rank': int(rank),
                'cluster': int(label),
                'cluster_size': int(count),
                'folder': os.path.basename(cluster_dir),
                'copied_images': int(sum(1 for row in manifest_rows if bool(row['copied']))),
                'missing_images': int(sum(1 for row in manifest_rows if not bool(row['copied']))),
            }
        )

    import pandas as pd

    pd.DataFrame(summary_rows).to_csv(os.path.join(export_dir, 'summary.csv'), index=False)
    _write_v4_log(
        args,
        dataset_name,
        (
            f'LargeClusterExport dir={export_dir}, clusters={len(summary_rows)}, '
            f'min_size={int(min_size)}, topk={int(topk)}, unresolved_files={int(unresolved_total)}'
        ),
    )
    return export_dir


def _connected_components_from_threshold(sim_ss: np.ndarray, threshold: float) -> np.ndarray:
    n = int(sim_ss.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=int)
    adjacency = np.asarray(sim_ss >= float(threshold), dtype=bool)
    np.fill_diagonal(adjacency, True)
    labels = -np.ones((n,), dtype=int)
    current = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        stack = [int(start)]
        labels[start] = current
        while stack:
            node = stack.pop()
            neighbors = np.where(adjacency[node])[0]
            for neigh in neighbors.tolist():
                if labels[int(neigh)] >= 0:
                    continue
                labels[int(neigh)] = current
                stack.append(int(neigh))
        current += 1
    return labels


def _community_clusters_from_similarity(
    sim_ss: np.ndarray,
    threshold: float,
    backend: str,
) -> np.ndarray:
    sim = np.asarray(sim_ss, dtype=np.float32)
    n = int(sim.shape[0])
    if n <= 1:
        return np.zeros((n,), dtype=int)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    tri_i, tri_j = np.triu_indices(n, k=1)
    edge_weights = sim[tri_i, tri_j]
    keep = (edge_weights >= float(threshold)) & (edge_weights > 0.0)
    for i, j, w in zip(tri_i[keep].tolist(), tri_j[keep].tolist(), edge_weights[keep].tolist()):
        graph.add_edge(int(i), int(j), weight=float(max(w, 1e-6)))
    backend_norm = str(backend).strip().lower()
    if backend_norm == 'leiden':
        backend_norm = 'louvain'
    communities: Sequence[Sequence[int]]
    if backend_norm == 'louvain' and graph.number_of_edges() > 0 and hasattr(nx.community, 'louvain_communities'):
        try:
            communities = nx.community.louvain_communities(graph, weight='weight', seed=42, resolution=1.0)
        except Exception:
            communities = [sorted(component) for component in nx.connected_components(graph)]
    else:
        communities = [sorted(component) for component in nx.connected_components(graph)]
    labels = -np.ones((n,), dtype=int)
    next_label = 0
    for members in communities:
        for node in members:
            labels[int(node)] = int(next_label)
        next_label += 1
    for idx in range(n):
        if labels[idx] >= 0:
            continue
        labels[idx] = next_label
        next_label += 1
    return labels


def _cluster_from_similarity(
    sim_ss: np.ndarray,
    threshold: float,
    backend: str,
    hdbscan_min_cluster_size: int = 2,
    hdbscan_min_samples: int = 1,
) -> np.ndarray:
    backend = str(backend)
    if backend == 'average_link':
        sim = np.asarray(sim_ss, dtype=np.float32)
        if sim.shape[0] <= 1:
            return np.zeros((sim.shape[0],), dtype=int)
        dist = np.maximum(0.0, 1.0 - np.clip(sim, -1.0, 1.0))
        np.fill_diagonal(dist, 0.0)
        condensed = ssd.squareform(dist, checks=False)
        tree = linkage(condensed, method='average')
        labels = fcluster(tree, t=float(np.maximum(0.0, 1.0 - float(threshold))), criterion='distance')
        return np.asarray(labels, dtype=int) - 1
    if backend == 'hclust':
        # Historical naming: this path is not classical hierarchical clustering.
        # `run_constrained_hclust` performs descending-similarity agglomeration via
        # thresholded union-find, so in bridge-heavy regimes it behaves closer to a
        # single-link / connected-components approximation.
        return run_constrained_hclust(sim_ss, threshold=float(threshold), anchor_ids=None)
    if backend in {'louvain', 'leiden'}:
        return _community_clusters_from_similarity(sim_ss, threshold=float(threshold), backend=str(backend))
    if backend == 'hdbscan':
        if hdbscan is None:
            print('  Discovery clustering warning: hdbscan is not installed; falling back to connected_components')
            backend = 'connected_components'
        else:
            dist = 1.0 - np.clip(np.asarray(sim_ss, dtype=np.float32), -1.0, 1.0)
            clusterer = hdbscan.HDBSCAN(
                metric='precomputed',
                min_cluster_size=max(2, int(hdbscan_min_cluster_size)),
                min_samples=max(1, int(hdbscan_min_samples)),
                cluster_selection_method='eom',
            )
            raw = clusterer.fit_predict(dist)
            raw = np.asarray(raw, dtype=int)
            if raw.size == 0:
                return raw
            next_label = int(np.max(raw)) + 1 if np.any(raw >= 0) else 0
            for idx in range(raw.shape[0]):
                if raw[idx] >= 0:
                    continue
                raw[idx] = next_label
                next_label += 1
            return raw
    return _connected_components_from_threshold(sim_ss, float(threshold))


def _merge_micro_clusters_average_link(
    cluster_labels: np.ndarray,
    edge_evidence: Mapping[str, np.ndarray],
    threshold: float,
    max_cluster_size: int,
    min_support_pairs: int,
    topk_pairs: int,
    threshold_delta: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    labels = np.asarray(cluster_labels, dtype=int)
    if labels.size == 0:
        return labels, {
            'micro_cluster_count_before': 0,
            'micro_cluster_count_after': 0,
            'micro_cluster_candidate_count': 0,
            'micro_cluster_merge_pairs': 0,
            'micro_cluster_merge_threshold': float('nan'),
        }
    cluster_ids, inverse = np.unique(labels, return_inverse=True)
    if cluster_ids.size <= 1:
        return labels, {
            'micro_cluster_count_before': int(cluster_ids.size),
            'micro_cluster_count_after': int(cluster_ids.size),
            'micro_cluster_candidate_count': int(cluster_ids.size),
            'micro_cluster_merge_pairs': 0,
            'micro_cluster_merge_threshold': float('nan'),
        }
    counts = np.bincount(inverse)
    candidate_mask = counts <= max(2, int(max_cluster_size))
    candidate_slots = np.where(candidate_mask)[0]
    if candidate_slots.size <= 1:
        return labels, {
            'micro_cluster_count_before': int(cluster_ids.size),
            'micro_cluster_count_after': int(cluster_ids.size),
            'micro_cluster_candidate_count': int(candidate_slots.size),
            'micro_cluster_merge_pairs': 0,
            'micro_cluster_merge_threshold': float('nan'),
        }

    global_sim = np.asarray(edge_evidence['global_sim'], dtype=np.float32)
    local_gate = np.asarray(edge_evidence['local_gate'], dtype=bool)
    reciprocal_overlap_gate = np.asarray(edge_evidence['reciprocal_overlap_gate'], dtype=bool)
    reciprocal_margin_gate = np.asarray(edge_evidence['reciprocal_margin_gate'], dtype=bool)
    reciprocal_support = np.asarray(edge_evidence['reciprocal_support'], dtype=np.float32)
    cross_support = local_gate | (reciprocal_overlap_gate & reciprocal_margin_gate & (reciprocal_support >= 0.10))

    cluster_members = [np.where(inverse == int(slot))[0] for slot in range(cluster_ids.size)]
    cluster_sim = np.full((candidate_slots.size, candidate_slots.size), -1.0, dtype=np.float32)
    np.fill_diagonal(cluster_sim, 1.0)
    merge_pairs = 0
    topk_pairs = max(1, int(topk_pairs))
    min_support_pairs = max(1, int(min_support_pairs))
    for a_pos in range(candidate_slots.size):
        a_slot = int(candidate_slots[a_pos])
        a_idx = cluster_members[a_slot]
        if a_idx.size == 0:
            continue
        for b_pos in range(a_pos + 1, candidate_slots.size):
            b_slot = int(candidate_slots[b_pos])
            b_idx = cluster_members[b_slot]
            if b_idx.size == 0:
                continue
            support_block = cross_support[np.ix_(a_idx, b_idx)]
            support_count = int(np.count_nonzero(support_block))
            if support_count < min_support_pairs:
                continue
            sim_block = global_sim[np.ix_(a_idx, b_idx)][support_block]
            if sim_block.size == 0:
                continue
            top_values = np.sort(sim_block.astype(np.float32))[-min(topk_pairs, sim_block.size):]
            score = float(np.mean(top_values))
            cluster_sim[a_pos, b_pos] = score
            cluster_sim[b_pos, a_pos] = score
            merge_pairs += 1

    if merge_pairs == 0:
        return labels, {
            'micro_cluster_count_before': int(cluster_ids.size),
            'micro_cluster_count_after': int(cluster_ids.size),
            'micro_cluster_candidate_count': int(candidate_slots.size),
            'micro_cluster_merge_pairs': 0,
            'micro_cluster_merge_threshold': float(max(0.0, float(threshold) - float(threshold_delta))),
        }

    merge_threshold = float(max(0.0, float(threshold) - float(threshold_delta)))
    merged_candidate = _cluster_from_similarity(
        cluster_sim,
        threshold=merge_threshold,
        backend='average_link',
    )
    slot_to_final = np.full((cluster_ids.size,), -1, dtype=int)
    next_label = 0
    merged_unique = np.unique(merged_candidate)
    for merged_id in merged_unique.tolist():
        slots = candidate_slots[np.where(merged_candidate == int(merged_id))[0]]
        for slot in slots.tolist():
            slot_to_final[int(slot)] = next_label
        next_label += 1
    for slot in range(cluster_ids.size):
        if slot_to_final[slot] >= 0:
            continue
        slot_to_final[slot] = next_label
        next_label += 1
    merged_labels = slot_to_final[inverse]
    _, merged_labels = np.unique(merged_labels, return_inverse=True)
    merged_labels = merged_labels.astype(int)
    return merged_labels, {
        'micro_cluster_count_before': int(cluster_ids.size),
        'micro_cluster_count_after': int(len(np.unique(merged_labels))),
        'micro_cluster_candidate_count': int(candidate_slots.size),
        'micro_cluster_merge_pairs': int(merge_pairs),
        'micro_cluster_merge_threshold': float(merge_threshold),
    }


def _normalized_cluster_centroids(
    sample_features: np.ndarray,
    cluster_labels: np.ndarray,
) -> Dict[int, np.ndarray]:
    feats = np.asarray(sample_features, dtype=np.float32)
    labels = np.asarray(cluster_labels, dtype=int)
    if feats.ndim != 2 or feats.shape[0] != labels.shape[0] or labels.size == 0:
        return {}
    centroids: Dict[int, np.ndarray] = {}
    for cluster_id in np.unique(labels).tolist():
        member_idx = np.where(labels == int(cluster_id))[0]
        if member_idx.size == 0:
            continue
        centroid = feats[member_idx].mean(axis=0).astype(np.float32)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-8:
            centroid = centroid / norm
        centroids[int(cluster_id)] = centroid.astype(np.float32)
    return centroids


def _rescue_small_clusters(
    cluster_labels: np.ndarray,
    edge_evidence: Mapping[str, np.ndarray],
    sample_features: Optional[np.ndarray],
    threshold: float,
    max_cluster_size: int,
    min_support_pairs: int,
    topk_pairs: int,
    threshold_delta: float,
    target_max_size: int,
    forbid_topk_largest: int,
    rescue_margin: float,
    rescue_conf_min: float,
    min_distinct_target_members: int,
    centroid_weight: float,
    centroid_min_sim: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    labels = np.asarray(cluster_labels, dtype=int)
    features = np.asarray(sample_features, dtype=np.float32) if sample_features is not None else np.zeros((0, 0), dtype=np.float32)
    centroid_weight = float(centroid_weight)
    centroid_min_sim = float(centroid_min_sim)
    use_centroid = (
        features.ndim == 2
        and features.shape[0] == labels.shape[0]
        and (abs(centroid_weight) > 1e-8 or centroid_min_sim > 0.0)
    )
    if labels.size == 0:
        return labels, {
            'small_cluster_rescue_count_before': 0,
            'small_cluster_rescue_count_after': 0,
            'small_cluster_rescue_candidate_count': 0,
            'small_cluster_rescue_merged': 0,
            'small_cluster_rescue_threshold': float('nan'),
            'small_cluster_rescue_target_max_size': int(target_max_size),
            'small_cluster_rescue_forbid_topk_largest': int(forbid_topk_largest),
            'small_cluster_rescue_margin': float(rescue_margin),
            'small_cluster_rescue_conf_min': float(rescue_conf_min),
            'small_cluster_rescue_min_distinct_target_members': int(min_distinct_target_members),
            'small_cluster_rescue_centroid_weight': float(centroid_weight),
            'small_cluster_rescue_centroid_min_sim': float(centroid_min_sim),
            'small_cluster_rescue_reject_large_target': 0,
            'small_cluster_rescue_reject_support': 0,
            'small_cluster_rescue_reject_target_members': 0,
            'small_cluster_rescue_reject_conf': 0,
            'small_cluster_rescue_reject_margin': 0,
            'small_cluster_rescue_reject_centroid': 0,
        }
    cluster_ids, inverse = np.unique(labels, return_inverse=True)
    counts = np.bincount(inverse)
    candidate_slots = np.where(counts <= max(1, int(max_cluster_size)))[0]
    if cluster_ids.size <= 1 or candidate_slots.size == 0:
        return labels, {
            'small_cluster_rescue_count_before': int(cluster_ids.size),
            'small_cluster_rescue_count_after': int(cluster_ids.size),
            'small_cluster_rescue_candidate_count': int(candidate_slots.size),
            'small_cluster_rescue_merged': 0,
            'small_cluster_rescue_threshold': float(max(0.0, float(threshold) - float(threshold_delta))),
            'small_cluster_rescue_target_max_size': int(target_max_size),
            'small_cluster_rescue_forbid_topk_largest': int(forbid_topk_largest),
            'small_cluster_rescue_margin': float(rescue_margin),
            'small_cluster_rescue_conf_min': float(rescue_conf_min),
            'small_cluster_rescue_min_distinct_target_members': int(min_distinct_target_members),
            'small_cluster_rescue_centroid_weight': float(centroid_weight),
            'small_cluster_rescue_centroid_min_sim': float(centroid_min_sim),
            'small_cluster_rescue_reject_large_target': 0,
            'small_cluster_rescue_reject_support': 0,
            'small_cluster_rescue_reject_target_members': 0,
            'small_cluster_rescue_reject_conf': 0,
            'small_cluster_rescue_reject_margin': 0,
            'small_cluster_rescue_reject_centroid': 0,
        }

    global_sim = np.asarray(edge_evidence['global_sim'], dtype=np.float32)
    edge_confidence = np.asarray(edge_evidence['edge_confidence'], dtype=np.float32)
    local_gate = np.asarray(edge_evidence['local_gate'], dtype=bool)
    reciprocal_gate = np.asarray(edge_evidence['reciprocal_gate'], dtype=bool)
    reciprocal_margin_gate = np.asarray(edge_evidence['reciprocal_margin_gate'], dtype=bool)
    reciprocal_overlap_gate = np.asarray(edge_evidence['reciprocal_overlap_gate'], dtype=bool)
    reciprocal_support = np.asarray(edge_evidence['reciprocal_support'], dtype=np.float32)
    primary_support = local_gate
    secondary_support = reciprocal_gate & reciprocal_margin_gate & reciprocal_overlap_gate & (reciprocal_support >= 0.10)
    label_map = labels.copy()
    rescue_threshold = float(max(0.0, float(threshold) - float(threshold_delta)))
    topk_pairs = max(1, int(topk_pairs))
    min_support_pairs = max(1, int(min_support_pairs))
    min_distinct_target_members = max(1, int(min_distinct_target_members))
    target_max_size = int(target_max_size)
    forbid_topk_largest = max(0, int(forbid_topk_largest))
    rescue_margin = float(max(0.0, rescue_margin))
    rescue_conf_min = float(max(0.0, rescue_conf_min))
    merged_count = 0
    reject_large_target = 0
    reject_support = 0
    reject_target_members = 0
    reject_conf = 0
    reject_margin = 0
    reject_centroid = 0

    for candidate_slot in sorted(candidate_slots.tolist(), key=lambda s: int(counts[int(s)])):
        candidate_label = int(cluster_ids[int(candidate_slot)])
        member_idx = np.where(label_map == candidate_label)[0]
        if member_idx.size == 0 or member_idx.size > int(max_cluster_size):
            continue
        live_labels, live_inverse = np.unique(label_map, return_inverse=True)
        live_counts = np.bincount(live_inverse)
        forbidden_large_cluster_labels = set()
        if forbid_topk_largest > 0 and live_labels.size > 0:
            ranked = sorted(
                ((int(live_counts[idx]), int(live_labels[idx])) for idx in range(live_labels.size)),
                reverse=True,
            )
            for _, lbl in ranked[:forbid_topk_largest]:
                forbidden_large_cluster_labels.add(int(lbl))
        cluster_centroids = _normalized_cluster_centroids(features, label_map) if use_centroid else {}
        candidate_centroid = cluster_centroids.get(candidate_label)
        best_target_label = None
        best_score = float('-inf')
        second_best_score = float('-inf')
        for target_label in np.unique(label_map).tolist():
            if int(target_label) == candidate_label:
                continue
            if int(target_label) in forbidden_large_cluster_labels:
                reject_large_target += 1
                continue
            target_idx = np.where(label_map == int(target_label))[0]
            if target_idx.size == 0:
                continue
            if target_max_size > 0 and target_idx.size > target_max_size:
                reject_large_target += 1
                continue
            primary_block = primary_support[np.ix_(member_idx, target_idx)]
            support_block = primary_block
            support_count = int(np.count_nonzero(support_block))
            if support_count < min_support_pairs:
                support_block = (primary_support | secondary_support)[np.ix_(member_idx, target_idx)]
                support_count = int(np.count_nonzero(support_block))
            if support_count < min_support_pairs:
                reject_support += 1
                continue
            _, support_cols = np.where(support_block)
            distinct_target_members = int(np.unique(support_cols).size)
            if distinct_target_members < min_distinct_target_members:
                reject_target_members += 1
                continue
            sim_block = global_sim[np.ix_(member_idx, target_idx)][support_block]
            if sim_block.size == 0:
                reject_support += 1
                continue
            conf_block = edge_confidence[np.ix_(member_idx, target_idx)][support_block]
            mean_conf = float(np.mean(conf_block)) if conf_block.size > 0 else float('nan')
            if np.isnan(mean_conf) or mean_conf < rescue_conf_min:
                reject_conf += 1
                continue
            top_values = np.sort(sim_block.astype(np.float32))[-min(topk_pairs, sim_block.size):]
            score = float(np.mean(top_values))
            if use_centroid:
                target_centroid = cluster_centroids.get(int(target_label))
                centroid_sim = float(np.dot(candidate_centroid, target_centroid)) if candidate_centroid is not None and target_centroid is not None else float('-inf')
                if centroid_sim < centroid_min_sim:
                    reject_centroid += 1
                    continue
                score += float(centroid_weight) * float(centroid_sim)
            if score > best_score:
                second_best_score = best_score
                best_score = score
                best_target_label = int(target_label)
            elif score > second_best_score:
                second_best_score = score
        if best_target_label is None or best_score < rescue_threshold:
            continue
        if np.isfinite(second_best_score) and (best_score - second_best_score) < rescue_margin:
            reject_margin += 1
            continue
        label_map[member_idx] = int(best_target_label)
        merged_count += 1

    _, merged_labels = np.unique(label_map, return_inverse=True)
    merged_labels = merged_labels.astype(int)
    return merged_labels, {
        'small_cluster_rescue_count_before': int(cluster_ids.size),
        'small_cluster_rescue_count_after': int(len(np.unique(merged_labels))),
        'small_cluster_rescue_candidate_count': int(candidate_slots.size),
        'small_cluster_rescue_merged': int(merged_count),
        'small_cluster_rescue_threshold': float(rescue_threshold),
        'small_cluster_rescue_target_max_size': int(target_max_size),
        'small_cluster_rescue_forbid_topk_largest': int(forbid_topk_largest),
        'small_cluster_rescue_margin': float(rescue_margin),
        'small_cluster_rescue_conf_min': float(rescue_conf_min),
        'small_cluster_rescue_min_distinct_target_members': int(min_distinct_target_members),
        'small_cluster_rescue_centroid_weight': float(centroid_weight),
        'small_cluster_rescue_centroid_min_sim': float(centroid_min_sim),
        'small_cluster_rescue_reject_large_target': int(reject_large_target),
        'small_cluster_rescue_reject_support': int(reject_support),
        'small_cluster_rescue_reject_target_members': int(reject_target_members),
        'small_cluster_rescue_reject_conf': int(reject_conf),
        'small_cluster_rescue_reject_margin': int(reject_margin),
        'small_cluster_rescue_reject_centroid': int(reject_centroid),
    }


def _community_split_from_edge_confidence(
    edge_confidence: np.ndarray,
    min_edge_weight: float,
    backend: str,
) -> np.ndarray:
    weights = np.asarray(edge_confidence, dtype=np.float32)
    n = int(weights.shape[0])
    if n <= 1:
        return np.zeros((n,), dtype=int)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    tri_i, tri_j = np.triu_indices(n, k=1)
    edge_weights = weights[tri_i, tri_j]
    keep = edge_weights >= float(min_edge_weight)
    for i, j, w in zip(tri_i[keep].tolist(), tri_j[keep].tolist(), edge_weights[keep].tolist()):
        graph.add_edge(int(i), int(j), weight=float(w))
    if graph.number_of_edges() <= 0:
        return np.zeros((n,), dtype=int)

    backend_norm = str(backend).strip().lower()
    if backend_norm == 'leiden':
        backend_norm = 'louvain'
    if backend_norm == 'louvain':
        communities = nx.community.louvain_communities(graph, weight='weight', seed=42, resolution=1.0)
        labels = -np.ones((n,), dtype=int)
        for community_id, members in enumerate(communities):
            for node in members:
                labels[int(node)] = int(community_id)
        next_label = int(np.max(labels)) + 1 if np.any(labels >= 0) else 0
        for idx in range(n):
            if labels[idx] >= 0:
                continue
            labels[idx] = next_label
            next_label += 1
        return labels
    return _connected_components_from_threshold(weights, threshold=float(min_edge_weight))


def _split_large_clusters(
    cluster_labels: np.ndarray,
    edge_evidence: Mapping[str, np.ndarray],
    sim_ss: np.ndarray,
    threshold: float,
    split_ratio: float,
    min_cluster_size: int,
    threshold_delta: float,
    split_backend: str,
    max_rounds: int,
    hdbscan_min_cluster_size: int,
    hdbscan_min_samples: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    labels = np.asarray(cluster_labels, dtype=int)
    n = int(labels.size)
    if n == 0:
        return labels, {
            'large_split_count_before': 0,
            'large_split_count_after': 0,
            'large_split_applied_clusters': 0,
            'large_split_rounds': 0,
            'large_split_trigger_size': 0,
            'large_split_backend': str(split_backend),
        }
    trigger_size = max(int(min_cluster_size), int(np.ceil(float(split_ratio) * max(1, n))))
    total_applied = 0
    rounds_used = 0
    current = labels.copy()
    before_count = int(len(np.unique(current)))
    for round_idx in range(max(1, int(max_rounds))):
        unique_labels, counts = np.unique(current, return_counts=True)
        oversized = [int(lbl) for lbl, count in zip(unique_labels.tolist(), counts.tolist()) if int(count) >= int(trigger_size)]
        if not oversized:
            break
        changed = False
        new_labels = current.copy()
        next_label = int(np.max(current)) + 1 if current.size > 0 else 0
        split_threshold = float(min(0.999, float(threshold) + float(threshold_delta) * float(round_idx + 1)))
        for cluster_id in oversized:
            member_idx = np.where(current == int(cluster_id))[0]
            if member_idx.size < int(trigger_size):
                continue
            sub_edge_conf = np.asarray(edge_evidence['edge_confidence'], dtype=np.float32)[np.ix_(member_idx, member_idx)]
            if str(split_backend).strip().lower() in {'louvain', 'leiden'}:
                sub_labels = _community_split_from_edge_confidence(
                    sub_edge_conf,
                    min_edge_weight=float(max(0.05, split_threshold * 0.5)),
                    backend=str(split_backend),
                )
            else:
                sub_sim = np.asarray(sim_ss[np.ix_(member_idx, member_idx)], dtype=np.float32)
                sub_labels = _cluster_from_similarity(
                    sub_sim,
                    threshold=split_threshold,
                    backend=str(split_backend),
                    hdbscan_min_cluster_size=int(hdbscan_min_cluster_size),
                    hdbscan_min_samples=int(hdbscan_min_samples),
                )
            sub_unique = np.unique(sub_labels)
            if sub_unique.size <= 1:
                continue
            changed = True
            total_applied += 1
            for sub_id in sub_unique.tolist():
                sub_member_idx = member_idx[np.where(sub_labels == int(sub_id))[0]]
                new_labels[sub_member_idx] = next_label
                next_label += 1
        if not changed:
            break
        _, current = np.unique(new_labels, return_inverse=True)
        current = current.astype(int)
        rounds_used = round_idx + 1
    return current, {
        'large_split_count_before': int(before_count),
        'large_split_count_after': int(len(np.unique(current))),
        'large_split_applied_clusters': int(total_applied),
        'large_split_rounds': int(rounds_used),
        'large_split_trigger_size': int(trigger_size),
        'large_split_backend': str(split_backend),
    }


def _edge_bucket_metrics(
    edge_evidence: Mapping[str, np.ndarray],
    final_labels: np.ndarray,
    gt_labels: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    keep_mask = np.asarray(edge_evidence['keep_mask'], dtype=bool)
    tri_mask = np.triu(np.ones_like(keep_mask, dtype=bool), k=1)
    kept_upper = keep_mask & tri_mask
    local_gate = np.asarray(edge_evidence['local_gate'], dtype=bool)
    reciprocal_gate = np.asarray(edge_evidence['reciprocal_gate'], dtype=bool)
    reciprocal_no_local_gate = np.asarray(edge_evidence.get('reciprocal_no_local_gate', np.zeros_like(keep_mask, dtype=bool)), dtype=bool)
    global_only_gate = np.asarray(edge_evidence['global_only_gate'], dtype=bool)
    high_degree_node = np.asarray(edge_evidence['high_degree_node'], dtype=bool)
    edge_confidence = np.asarray(edge_evidence['edge_confidence'], dtype=np.float32)

    reciprocal_only = reciprocal_gate & ~local_gate & ~global_only_gate
    reciprocal_local = reciprocal_gate & local_gate
    local_only = local_gate & ~reciprocal_gate & ~global_only_gate
    global_only = global_only_gate
    high_degree_pair = (high_degree_node[:, None] | high_degree_node[None, :]) & tri_mask

    labels = np.asarray(final_labels, dtype=int)
    giant_interior = np.zeros_like(tri_mask, dtype=bool)
    giant_boundary = np.zeros_like(tri_mask, dtype=bool)
    non_giant_interior = np.zeros_like(tri_mask, dtype=bool)
    if labels.size > 0:
        unique_labels, counts = np.unique(labels, return_counts=True)
        if unique_labels.size > 0:
            giant_label = int(unique_labels[int(np.argmax(counts))])
            giant_nodes = labels == giant_label
            same_cluster = (labels[:, None] == labels[None, :]) & tri_mask
            giant_interior = (giant_nodes[:, None] & giant_nodes[None, :]) & same_cluster
            giant_boundary = ((giant_nodes[:, None] ^ giant_nodes[None, :]) & tri_mask)
            non_giant_interior = (~giant_nodes[:, None] & ~giant_nodes[None, :]) & same_cluster

    def _ratio(mask: np.ndarray, denom_mask: Optional[np.ndarray] = None) -> float:
        mask_bool = np.asarray(mask, dtype=bool)
        if denom_mask is None:
            denom = int(np.count_nonzero(tri_mask))
            return float(np.count_nonzero(mask_bool & tri_mask) / max(1, denom))
        denom_bool = np.asarray(denom_mask, dtype=bool)
        denom = int(np.count_nonzero(denom_bool))
        return float(np.count_nonzero(mask_bool & denom_bool) / max(1, denom))

    metrics = {
        'bucket_reciprocal_only_ratio': _ratio(reciprocal_only, kept_upper),
        'bucket_reciprocal_no_local_ratio': _ratio(reciprocal_no_local_gate, kept_upper),
        'bucket_reciprocal_local_ratio': _ratio(reciprocal_local, kept_upper),
        'bucket_local_only_ratio': _ratio(local_only, kept_upper),
        'bucket_global_only_ratio': _ratio(global_only, kept_upper),
        'bucket_high_degree_ratio': _ratio(high_degree_pair, kept_upper),
        'bucket_boundary_ratio': _ratio(giant_boundary, kept_upper),
        'role_giant_interior_ratio': _ratio(giant_interior, kept_upper),
        'role_giant_boundary_ratio': _ratio(giant_boundary, kept_upper),
        'role_non_giant_interior_ratio': _ratio(non_giant_interior, kept_upper),
        'giant_confidence_p50': _safe_percentile(edge_confidence[kept_upper & giant_interior], 50) if np.any(kept_upper & giant_interior) else float('nan'),
        'giant_confidence_p90': _safe_percentile(edge_confidence[kept_upper & giant_interior], 90) if np.any(kept_upper & giant_interior) else float('nan'),
        'boundary_confidence_p50': _safe_percentile(edge_confidence[kept_upper & giant_boundary], 50) if np.any(kept_upper & giant_boundary) else float('nan'),
        'boundary_confidence_p90': _safe_percentile(edge_confidence[kept_upper & giant_boundary], 90) if np.any(kept_upper & giant_boundary) else float('nan'),
    }

    if gt_labels is not None:
        gt = np.asarray(gt_labels, dtype=int)
        valid_gt = (gt >= 0)
        valid_pair = (valid_gt[:, None] & valid_gt[None, :]) & tri_mask
        same_id = (gt[:, None] == gt[None, :]) & valid_pair

        def _precision(mask: np.ndarray) -> float:
            denom_mask = kept_upper & np.asarray(mask, dtype=bool)
            denom = int(np.count_nonzero(denom_mask))
            if denom <= 0:
                return float('nan')
            return float(np.count_nonzero(same_id & denom_mask) / denom)

        metrics.update(
            {
                'val_edge_precision_all': _precision(np.ones_like(tri_mask, dtype=bool)),
                'val_edge_precision_reciprocal_only': _precision(reciprocal_only),
                'val_edge_precision_reciprocal_no_local': _precision(reciprocal_no_local_gate),
                'val_edge_precision_reciprocal_local': _precision(reciprocal_local),
                'val_edge_precision_local_only': _precision(local_only),
                'val_edge_precision_global_only': _precision(global_only),
                'val_edge_precision_high_degree': _precision(high_degree_pair),
                'val_edge_precision_boundary': _precision(giant_boundary),
            }
        )
    return metrics


def prepare_discovery_cache_from_dataset(
    encoder: torch.nn.Module,
    wl_dataset,
    transform,
    identity_encoder: IdentityLabelEncoder,
    image_preprocess,
    device: str,
    eval_batch_size: int,
    num_workers: int,
    seed: int,
    eval_hflip_tta: bool = False,
    enable_salamander_pair_verifier: bool = False,
    salamander_pair_image_size: int = 96,
    secondary_backbone: str = 'none',
    secondary_backbone_topk: int = 20,
    secondary_backbone_batch_size: int = 16,
    secondary_backbone_apply_preprocess: bool = False,
) -> Optional[Dict[str, Any]]:
    if wl_dataset is None or len(wl_dataset) == 0:
        return None
    print('      [discovery cache] extracting embeddings...')
    feats, labels, records, embedding_debug = _extract_dataset_embeddings_with_debug(
        encoder=encoder,
        wl_dataset=wl_dataset,
        transform=transform,
        identity_encoder=identity_encoder,
        image_preprocess=image_preprocess,
        device=device,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        seed=seed,
        eval_hflip_tta=bool(eval_hflip_tta),
    )
    if feats.size == 0:
        return None
    labels = np.asarray(labels)
    has_gt = bool(labels.size > 0 and np.any(labels >= 0))
    gt_labels = labels.astype(int) if has_gt else np.zeros((len(feats),), dtype=int)
    dataset_label = ''
    if hasattr(wl_dataset, 'metadata') and getattr(wl_dataset, 'metadata', None) is not None and len(wl_dataset.metadata) > 0:
        if 'dataset' in wl_dataset.metadata.columns:
            dataset_label = str(wl_dataset.metadata['dataset'].iloc[0])
    pair_descriptor_cache = None
    if bool(enable_salamander_pair_verifier) and dataset_label == 'SalamanderID2025':
        print('      [discovery cache] computing Salamander pair descriptors...')
        pair_descriptor_cache = _compute_salamander_pair_descriptor_cache(
            wl_dataset,
            image_preprocess,
            image_size=int(salamander_pair_image_size),
        )
    secondary_query_feats = None
    if _resolve_secondary_backbone_model_name(str(secondary_backbone)):
        print(f'      [discovery cache] extracting secondary backbone={secondary_backbone} features...')
        secondary_query_feats = _extract_secondary_backbone_features(
            wl_dataset,
            image_preprocess,
            backbone_variant=str(secondary_backbone),
            device=str(device),
            batch_size=int(secondary_backbone_batch_size),
            apply_image_preprocess=bool(secondary_backbone_apply_preprocess),
        )
    return {
        'query_feats': np.asarray(feats),
        'query_records': list(records),
        'gt_labels': gt_labels,
        'has_gt': bool(has_gt),
        'size': int(len(feats)),
        'embedding_debug': dict(embedding_debug),
        'pair_descriptor_cache': pair_descriptor_cache,
        'secondary_query_feats': secondary_query_feats,
        'secondary_backbone': str(secondary_backbone),
        'secondary_backbone_topk': int(secondary_backbone_topk),
    }


def fit_linear_edge_scorer_from_cache(
    cache: Mapping[str, Any],
    *,
    qe_k: int,
    qe_alpha: float,
    reranker: Optional[LocalFeatureReranker],
    rerank_topk: int,
    rerank_alpha_ss: float,
    residual_mutual_topk: int,
    graph_min_confidence: float,
    edge_feature_normalization: str,
    edge_weight_global_strength: float,
    edge_weight_global_margin: float,
    edge_weight_reciprocal: float,
    edge_weight_local: float,
    local_gate_threshold: float,
    recip_only_threshold_bonus: float,
    recip_no_local_threshold_bonus: float,
    edge_scorer_max_pairs: int,
    edge_scorer_min_positive_pairs: int,
    bridge_suppression_giant_ratio: float = 0.0,
    bridge_suppression_threshold_penalty: float = 0.0,
    bridge_suppression_overlap_max: float = 0.22,
    salamander_pair_topk: int = 12,
    secondary_backbone_topk: int = 20,
    embedding_postprocess: str = 'none',
    embedding_postprocess_dim: int = 0,
    embedding_postprocess_reg: float = 1e-4,
    embedding_fusion_mode: str = 'none',
    embedding_fusion_weight: float = 0.5,
    embedding_fusion_state: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    gt_labels = np.asarray(cache.get('gt_labels', np.zeros((0,), dtype=int)), dtype=int)
    if gt_labels.size <= 1 or not np.any(gt_labels >= 0):
        return None
    query_feats = np.asarray(cache['query_feats'], dtype=np.float32)
    query_feats = _fuse_embedding_features(
        query_feats,
        cache.get('secondary_query_feats'),
        mode=str(embedding_fusion_mode),
        secondary_weight=float(embedding_fusion_weight),
        fusion_state=embedding_fusion_state,
    )
    postprocess_state = _fit_embedding_postprocess_state(
        query_feats,
        mode=str(embedding_postprocess),
        output_dim=int(embedding_postprocess_dim),
        reg=float(embedding_postprocess_reg),
    )
    query_feats = _apply_embedding_postprocess(query_feats, postprocess_state)
    feats_qe = query_expansion(query_feats, k=int(qe_k), alpha=float(qe_alpha))
    sim_ss = feats_qe.dot(feats_qe.T)
    sim_ss_global = np.asarray(sim_ss, dtype=np.float32).copy()
    ss_rerank_stats = None
    local_sim_ss = None
    if reranker is not None and reranker.is_enabled():
        sim_ss, ss_rerank_stats = fuse_similarity_with_local_rerank(
            sim_ss,
            sample_records=list(cache['query_records']),
            proto_labels=[],
            exemplar_bank=None,
            reranker=reranker,
            topk=int(rerank_topk),
            topid=0,
            alpha_ss=float(rerank_alpha_ss),
            alpha_id=0.0,
            enable_identity=False,
        )
        local_sim_ss = getattr(ss_rerank_stats, 'sample_sample_local_scores', None)
    pair_aux_evidence = _merge_pair_aux_evidence(
        _build_salamander_pair_aux_evidence(
            sim_ss_global,
            cache.get('pair_descriptor_cache'),
            topk=int(salamander_pair_topk),
        ),
        _build_secondary_backbone_pair_aux_evidence(
            sim_ss_global,
            cache.get('secondary_query_feats'),
            topk=int(secondary_backbone_topk),
        ),
    )
    edge_evidence = build_edge_evidence(
        query_features_qe=feats_qe,
        sample_similarity=sim_ss_global,
        local_similarity=local_sim_ss,
        graph_min_confidence=float(graph_min_confidence),
        base_alpha_ss=float(rerank_alpha_ss),
        reciprocal_topk=max(5, int(residual_mutual_topk) if int(residual_mutual_topk) > 0 else 10),
        feature_normalization=str(edge_feature_normalization),
        weight_global_strength=float(edge_weight_global_strength),
        weight_global_margin=float(edge_weight_global_margin),
        weight_reciprocal=float(edge_weight_reciprocal),
        weight_local=float(edge_weight_local),
        local_gate_threshold=float(local_gate_threshold),
        recip_only_threshold_bonus=float(recip_only_threshold_bonus),
        recip_no_local_threshold_bonus=float(recip_no_local_threshold_bonus),
        bridge_suppression_giant_ratio=float(bridge_suppression_giant_ratio),
        bridge_suppression_threshold_penalty=float(bridge_suppression_threshold_penalty),
        bridge_suppression_overlap_max=float(bridge_suppression_overlap_max),
        pair_aux_evidence=pair_aux_evidence,
    )
    return _fit_linear_edge_scorer_from_evidence(
        edge_evidence,
        gt_labels,
        max_pairs=int(edge_scorer_max_pairs),
        min_positive_pairs=int(edge_scorer_min_positive_pairs),
    )


def _prototype_attach_mask(
    sample_features: np.ndarray,
    prototype_memory: Optional[PrototypeMemory],
    *,
    attach_threshold: float,
    attach_margin: float,
    embedding_postprocess_state: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats = np.asarray(sample_features, dtype=np.float32)
    if embedding_postprocess_state is not None:
        state_mean = np.asarray(embedding_postprocess_state.get('mean', np.zeros((1, feats.shape[1]), dtype=np.float32)), dtype=np.float32)
        raw_dim = int(state_mean.shape[1]) if state_mean.ndim == 2 else int(state_mean.shape[0])
        out_dim = int(embedding_postprocess_state.get('output_dim', raw_dim))
        if feats.ndim == 2 and feats.shape[1] == raw_dim:
            feats = _apply_embedding_postprocess(feats, embedding_postprocess_state)
        elif feats.ndim == 2 and feats.shape[1] == out_dim:
            feats = _normalize_rows_np(feats)
        else:
            raise ValueError(
                f'Prototype attach received sample features with dim={feats.shape[1]} '
                f'but embedding postprocess expects raw_dim={raw_dim} or output_dim={out_dim}'
            )
    else:
        feats = feats.astype(np.float32)
    n = int(feats.shape[0])
    if prototype_memory is None or n == 0:
        return (
            np.zeros((n,), dtype=bool),
            -np.ones((n,), dtype=int),
            np.zeros((n, 0), dtype=np.float32),
        )
    proto, proto_labels = prototype_memory.normalized_prototypes()
    if proto.shape[0] == 0:
        return (
            np.zeros((n,), dtype=bool),
            -np.ones((n,), dtype=int),
            np.zeros((n, 0), dtype=np.float32),
        )
    proto_np = proto.detach().cpu().numpy().astype(np.float32)
    proto_np = _apply_embedding_postprocess(proto_np, embedding_postprocess_state)
    proto_labels_np = proto_labels.detach().cpu().numpy().astype(int)
    proto_sim = feats.dot(proto_np.T).astype(np.float32)
    if proto_sim.shape[1] == 1:
        top1_idx = np.zeros((n,), dtype=int)
        top1 = proto_sim[:, 0]
        top2 = np.full((n,), -1.0, dtype=np.float32)
    else:
        order = np.argsort(proto_sim, axis=1)
        top1_idx = order[:, -1].astype(int)
        top1 = proto_sim[np.arange(n), top1_idx].astype(np.float32)
        top2 = proto_sim[np.arange(n), order[:, -2]].astype(np.float32)
    attach_mask = (top1 >= float(attach_threshold)) & ((top1 - top2) >= float(attach_margin))
    attached_labels = np.full((n,), -1, dtype=int)
    if np.any(attach_mask):
        attached_labels[attach_mask] = proto_labels_np[top1_idx[attach_mask]]
    return attach_mask.astype(bool), attached_labels.astype(int), proto_sim


def _prototype_rescue_small_clusters(
    cluster_labels: np.ndarray,
    proto_sim: np.ndarray,
    proto_labels: np.ndarray,
    *,
    max_cluster_size: int,
    rescue_threshold: float,
    rescue_margin: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    labels = np.asarray(cluster_labels, dtype=int).copy()
    scores = np.asarray(proto_sim, dtype=np.float32)
    proto_ids = np.asarray(proto_labels, dtype=int)
    stats: Dict[str, Any] = {
        'hybrid_proto_rescued_clusters': 0,
        'hybrid_proto_rescued_samples': 0,
    }
    if labels.size == 0 or scores.ndim != 2 or scores.shape[1] == 0:
        return labels, stats
    for cid in np.unique(labels).tolist():
        member_idx = np.where(labels == int(cid))[0]
        if member_idx.size == 0 or member_idx.size > int(max_cluster_size):
            continue
        cluster_scores = scores[member_idx]
        mean_scores = cluster_scores.mean(axis=0)
        best_idx = int(np.argmax(mean_scores))
        best_score = float(mean_scores[best_idx])
        if mean_scores.shape[0] > 1:
            second_score = float(np.partition(mean_scores, -2)[-2])
        else:
            second_score = -1.0
        if best_score < float(rescue_threshold):
            continue
        if (best_score - second_score) < float(rescue_margin):
            continue
        labels[member_idx] = int(proto_ids[best_idx])
        stats['hybrid_proto_rescued_clusters'] += 1
        stats['hybrid_proto_rescued_samples'] += int(member_idx.size)
    return labels, stats


def infer_clusters_pure_discovery(
    query_feats: np.ndarray,
    query_records: Sequence[Mapping[str, Any]],
    cluster_eps: float,
    qe_k: int,
    qe_alpha: float,
    reranker: Optional[LocalFeatureReranker],
    rerank_topk: int,
    rerank_alpha_ss: float,
    residual_mutual_topk: int,
    residual_min_sim: float,
    graph_min_confidence: float,
    cluster_backend: str,
    split_large_clusters: bool,
    split_large_cluster_ratio: float,
    split_large_cluster_min_size: int,
    split_large_cluster_threshold_delta: float,
    split_large_cluster_max_rounds: int,
    split_large_cluster_backend: str,
    small_cluster_rescue: bool,
    small_cluster_rescue_max_size: int,
    small_cluster_rescue_min_support_pairs: int,
    small_cluster_rescue_topk_pairs: int,
    small_cluster_rescue_threshold_delta: float,
    small_cluster_rescue_target_max_size: int,
    small_cluster_rescue_forbid_topk_largest: int,
    small_cluster_rescue_margin: float,
    small_cluster_rescue_conf_min: float,
    small_cluster_rescue_min_distinct_target_members: int,
    cluster_merge_average_link: bool,
    cluster_merge_max_size: int,
    cluster_merge_min_support_pairs: int,
    cluster_merge_topk_pairs: int,
    cluster_merge_threshold_delta: float,
    hdbscan_min_cluster_size: int,
    hdbscan_min_samples: int,
    small_cluster_rescue_centroid_weight: float = 0.0,
    small_cluster_rescue_centroid_min_sim: float = 0.0,
    edge_feature_normalization: str = 'robust_quantile',
    edge_weight_global_strength: float = 0.35,
    edge_weight_global_margin: float = 0.25,
    edge_weight_reciprocal: float = 0.20,
    edge_weight_local: float = 0.20,
    local_gate_threshold: float = 0.50,
    recip_only_threshold_bonus: float = 0.06,
    recip_no_local_threshold_bonus: float = 0.0,
    bridge_suppression_giant_ratio: float = 0.0,
    bridge_suppression_threshold_penalty: float = 0.0,
    bridge_suppression_overlap_max: float = 0.22,
    learn_edge_scorer: bool = False,
    edge_scorer_max_pairs: int = 60000,
    edge_scorer_min_positive_pairs: int = 64,
    edge_scorer_blend: float = 0.50,
    learned_edge_scorer: Optional[Mapping[str, Any]] = None,
    gt_labels: Optional[np.ndarray] = None,
    pair_descriptor_cache: Optional[Mapping[str, np.ndarray]] = None,
    salamander_pair_topk: int = 12,
    secondary_query_feats: Optional[np.ndarray] = None,
    secondary_backbone_topk: int = 20,
    embedding_postprocess: str = 'none',
    embedding_postprocess_dim: int = 0,
    embedding_postprocess_reg: float = 1e-4,
    embedding_fusion_mode: str = 'none',
    embedding_fusion_weight: float = 0.5,
    embedding_fusion_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    n_samples = int(query_feats.shape[0])
    if n_samples == 0:
        empty = np.zeros((0,), dtype=int)
        return {
            'final_labels': empty,
            'n_clusters': 0,
            'kept_pairs': 0,
            'ss_rerank_stats': None,
            'sim_top1_p10': float('nan'),
            'sim_top1_p50': float('nan'),
            'sim_top1_p90': float('nan'),
            'cluster_backend': str(cluster_backend),
        }
    query_feats = np.asarray(query_feats, dtype=np.float32)
    query_feats = _fuse_embedding_features(
        query_feats,
        secondary_query_feats,
        mode=str(embedding_fusion_mode),
        secondary_weight=float(embedding_fusion_weight),
        fusion_state=embedding_fusion_state,
    )
    postprocess_state = _fit_embedding_postprocess_state(
        query_feats,
        mode=str(embedding_postprocess),
        output_dim=int(embedding_postprocess_dim),
        reg=float(embedding_postprocess_reg),
    )
    query_feats = _apply_embedding_postprocess(query_feats, postprocess_state)
    feats_qe = query_expansion(query_feats, k=int(qe_k), alpha=float(qe_alpha))
    sim_ss = feats_qe.dot(feats_qe.T)
    sim_ss_global = np.asarray(sim_ss, dtype=np.float32).copy()
    ss_rerank_stats = None
    local_sim_ss = None
    if reranker is not None and reranker.is_enabled():
        sim_ss, ss_rerank_stats = fuse_similarity_with_local_rerank(
            sim_ss,
            sample_records=query_records,
            proto_labels=[],
            exemplar_bank=None,
            reranker=reranker,
            topk=int(rerank_topk),
            topid=0,
            alpha_ss=float(rerank_alpha_ss),
            alpha_id=0.0,
            enable_identity=False,
        )
        local_sim_ss = getattr(ss_rerank_stats, 'sample_sample_local_scores', None)
    pair_aux_evidence = _merge_pair_aux_evidence(
        _build_salamander_pair_aux_evidence(
            sim_ss_global,
            pair_descriptor_cache,
            topk=int(salamander_pair_topk),
        ),
        _build_secondary_backbone_pair_aux_evidence(
            sim_ss_global,
            secondary_query_feats,
            topk=int(secondary_backbone_topk),
        ),
    )
    edge_evidence = build_edge_evidence(
        query_features_qe=feats_qe,
        sample_similarity=sim_ss_global,
        local_similarity=local_sim_ss,
        graph_min_confidence=float(graph_min_confidence),
        base_alpha_ss=float(rerank_alpha_ss),
        reciprocal_topk=max(5, int(residual_mutual_topk) if int(residual_mutual_topk) > 0 else 10),
        feature_normalization=str(edge_feature_normalization),
        weight_global_strength=float(edge_weight_global_strength),
        weight_global_margin=float(edge_weight_global_margin),
        weight_reciprocal=float(edge_weight_reciprocal),
        weight_local=float(edge_weight_local),
        local_gate_threshold=float(local_gate_threshold),
        recip_only_threshold_bonus=float(recip_only_threshold_bonus),
        recip_no_local_threshold_bonus=float(recip_no_local_threshold_bonus),
        bridge_suppression_giant_ratio=float(bridge_suppression_giant_ratio),
        bridge_suppression_threshold_penalty=float(bridge_suppression_threshold_penalty),
        bridge_suppression_overlap_max=float(bridge_suppression_overlap_max),
        pair_aux_evidence=pair_aux_evidence,
    )
    scorer_state = dict(learned_edge_scorer) if learned_edge_scorer is not None else None
    if scorer_state is None and bool(learn_edge_scorer) and gt_labels is not None:
        scorer_state = _fit_linear_edge_scorer_from_evidence(
            edge_evidence,
            np.asarray(gt_labels, dtype=int),
            max_pairs=int(edge_scorer_max_pairs),
            min_positive_pairs=int(edge_scorer_min_positive_pairs),
        )
        if scorer_state is not None:
            edge_evidence = build_edge_evidence(
                query_features_qe=feats_qe,
                sample_similarity=sim_ss_global,
                local_similarity=local_sim_ss,
                graph_min_confidence=float(graph_min_confidence),
                base_alpha_ss=float(rerank_alpha_ss),
                reciprocal_topk=max(5, int(residual_mutual_topk) if int(residual_mutual_topk) > 0 else 10),
                feature_normalization=str(edge_feature_normalization),
                weight_global_strength=float(edge_weight_global_strength),
                weight_global_margin=float(edge_weight_global_margin),
                weight_reciprocal=float(edge_weight_reciprocal),
                weight_local=float(edge_weight_local),
                local_gate_threshold=float(local_gate_threshold),
                recip_only_threshold_bonus=float(recip_only_threshold_bonus),
                recip_no_local_threshold_bonus=float(recip_no_local_threshold_bonus),
                bridge_suppression_giant_ratio=float(bridge_suppression_giant_ratio),
                bridge_suppression_threshold_penalty=float(bridge_suppression_threshold_penalty),
                bridge_suppression_overlap_max=float(bridge_suppression_overlap_max),
                pair_aux_evidence=pair_aux_evidence,
                learned_edge_scorer=scorer_state,
                learned_edge_scorer_blend=float(edge_scorer_blend),
            )
    elif scorer_state is not None:
        edge_evidence = build_edge_evidence(
            query_features_qe=feats_qe,
            sample_similarity=sim_ss_global,
            local_similarity=local_sim_ss,
            graph_min_confidence=float(graph_min_confidence),
            base_alpha_ss=float(rerank_alpha_ss),
            reciprocal_topk=max(5, int(residual_mutual_topk) if int(residual_mutual_topk) > 0 else 10),
            feature_normalization=str(edge_feature_normalization),
            weight_global_strength=float(edge_weight_global_strength),
            weight_global_margin=float(edge_weight_global_margin),
            weight_reciprocal=float(edge_weight_reciprocal),
            weight_local=float(edge_weight_local),
            local_gate_threshold=float(local_gate_threshold),
            recip_only_threshold_bonus=float(recip_only_threshold_bonus),
            recip_no_local_threshold_bonus=float(recip_no_local_threshold_bonus),
            bridge_suppression_giant_ratio=float(bridge_suppression_giant_ratio),
            bridge_suppression_threshold_penalty=float(bridge_suppression_threshold_penalty),
            bridge_suppression_overlap_max=float(bridge_suppression_overlap_max),
            pair_aux_evidence=pair_aux_evidence,
            learned_edge_scorer=scorer_state,
            learned_edge_scorer_blend=float(edge_scorer_blend),
        )
    sim_ss = fuse_similarity_with_edge_gating(edge_evidence)
    sim_ss, kept_pairs = _apply_mutual_knn_filter(
        sim_ss,
        topk=int(residual_mutual_topk),
        min_sim=float(residual_min_sim),
    )
    threshold = eps_to_similarity_threshold(float(cluster_eps))
    threshold_debug = _threshold_graph_debug(sim_ss, threshold=threshold)
    cluster_labels = _cluster_from_similarity(
        sim_ss,
        threshold=threshold,
        backend=str(cluster_backend),
        hdbscan_min_cluster_size=int(hdbscan_min_cluster_size),
        hdbscan_min_samples=int(hdbscan_min_samples),
    )
    split_stats = {
        'large_split_count_before': int(len(np.unique(cluster_labels))),
        'large_split_count_after': int(len(np.unique(cluster_labels))),
        'large_split_applied_clusters': 0,
        'large_split_rounds': 0,
        'large_split_trigger_size': 0,
    }
    if bool(split_large_clusters):
        cluster_labels, split_stats = _split_large_clusters(
            cluster_labels=np.asarray(cluster_labels, dtype=int),
            edge_evidence=edge_evidence,
            sim_ss=np.asarray(sim_ss, dtype=np.float32),
            threshold=float(threshold),
            split_ratio=float(split_large_cluster_ratio),
            min_cluster_size=int(split_large_cluster_min_size),
            threshold_delta=float(split_large_cluster_threshold_delta),
            split_backend=str(split_large_cluster_backend),
            max_rounds=int(split_large_cluster_max_rounds),
            hdbscan_min_cluster_size=int(hdbscan_min_cluster_size),
            hdbscan_min_samples=int(hdbscan_min_samples),
        )
    rescue_stats = {
        'small_cluster_rescue_count_before': int(len(np.unique(cluster_labels))),
        'small_cluster_rescue_count_after': int(len(np.unique(cluster_labels))),
        'small_cluster_rescue_candidate_count': 0,
        'small_cluster_rescue_merged': 0,
        'small_cluster_rescue_threshold': float('nan'),
        'small_cluster_rescue_target_max_size': int(small_cluster_rescue_target_max_size),
        'small_cluster_rescue_forbid_topk_largest': int(small_cluster_rescue_forbid_topk_largest),
        'small_cluster_rescue_margin': float(small_cluster_rescue_margin),
        'small_cluster_rescue_conf_min': float(small_cluster_rescue_conf_min),
        'small_cluster_rescue_min_distinct_target_members': int(small_cluster_rescue_min_distinct_target_members),
        'small_cluster_rescue_centroid_weight': float(small_cluster_rescue_centroid_weight),
        'small_cluster_rescue_centroid_min_sim': float(small_cluster_rescue_centroid_min_sim),
        'small_cluster_rescue_reject_large_target': 0,
        'small_cluster_rescue_reject_support': 0,
        'small_cluster_rescue_reject_target_members': 0,
        'small_cluster_rescue_reject_conf': 0,
        'small_cluster_rescue_reject_margin': 0,
        'small_cluster_rescue_reject_centroid': 0,
    }
    if bool(small_cluster_rescue):
        cluster_labels, rescue_stats = _rescue_small_clusters(
            cluster_labels=np.asarray(cluster_labels, dtype=int),
            edge_evidence=edge_evidence,
            sample_features=feats_qe,
            threshold=float(threshold),
            max_cluster_size=int(small_cluster_rescue_max_size),
            min_support_pairs=int(small_cluster_rescue_min_support_pairs),
            topk_pairs=int(small_cluster_rescue_topk_pairs),
            threshold_delta=float(small_cluster_rescue_threshold_delta),
            target_max_size=int(small_cluster_rescue_target_max_size),
            forbid_topk_largest=int(small_cluster_rescue_forbid_topk_largest),
            rescue_margin=float(small_cluster_rescue_margin),
            rescue_conf_min=float(small_cluster_rescue_conf_min),
            min_distinct_target_members=int(small_cluster_rescue_min_distinct_target_members),
            centroid_weight=float(small_cluster_rescue_centroid_weight),
            centroid_min_sim=float(small_cluster_rescue_centroid_min_sim),
        )
    merge_stats = {
        'micro_cluster_count_before': int(len(np.unique(cluster_labels))),
        'micro_cluster_count_after': int(len(np.unique(cluster_labels))),
        'micro_cluster_candidate_count': 0,
        'micro_cluster_merge_pairs': 0,
        'micro_cluster_merge_threshold': float('nan'),
    }
    if bool(cluster_merge_average_link):
        cluster_labels, merge_stats = _merge_micro_clusters_average_link(
            cluster_labels=np.asarray(cluster_labels, dtype=int),
            edge_evidence=edge_evidence,
            threshold=threshold,
            max_cluster_size=int(cluster_merge_max_size),
            min_support_pairs=int(cluster_merge_min_support_pairs),
            topk_pairs=int(cluster_merge_topk_pairs),
            threshold_delta=float(cluster_merge_threshold_delta),
        )
    sim_no_diag = np.asarray(sim_ss, dtype=np.float32).copy()
    np.fill_diagonal(sim_no_diag, -1.0)
    top1 = np.max(sim_no_diag, axis=1) if sim_no_diag.size > 0 else np.zeros((0,), dtype=np.float32)
    edge_metrics = _edge_debug_metrics(
        edge_evidence=edge_evidence,
        ss_rerank_stats=ss_rerank_stats,
        sim_ss=sim_ss,
        threshold=threshold,
    )
    bucket_metrics = _edge_bucket_metrics(
        edge_evidence=edge_evidence,
        final_labels=np.asarray(cluster_labels, dtype=int),
        gt_labels=(None if gt_labels is None else np.asarray(gt_labels, dtype=int)),
    )
    result = {
        'final_labels': np.asarray(cluster_labels, dtype=int),
        'n_clusters': int(len(np.unique(cluster_labels))),
        'kept_pairs': int(kept_pairs),
        'ss_rerank_stats': ss_rerank_stats,
        'sim_top1_p10': _safe_percentile(top1, 10),
        'sim_top1_p50': _safe_percentile(top1, 50),
        'sim_top1_p90': _safe_percentile(top1, 90),
        'cluster_backend': str(cluster_backend),
        'learned_edge_scorer_state': scorer_state,
        'embedding_postprocess': str(embedding_postprocess),
        'embedding_postprocess_dim': int(postprocess_state.get('output_dim', query_feats.shape[1]) if postprocess_state is not None else query_feats.shape[1]),
        'embedding_fusion_mode': str(embedding_fusion_mode),
        'embedding_fusion_weight': float(embedding_fusion_weight),
        'embedding_fusion_trainable': float(1.0 if embedding_fusion_state is not None else 0.0),
    }
    result.update(edge_metrics)
    result.update(bucket_metrics)
    result.update(split_stats)
    result.update(rescue_stats)
    result.update(merge_stats)
    result.update(_compute_cluster_size_summary(np.asarray(cluster_labels, dtype=int)))
    return result


def compute_pure_discovery_val_metrics_from_cache(
    cache: Mapping[str, Any],
    cluster_eps: float,
    qe_k: int,
    qe_alpha: float,
    reranker: Optional[LocalFeatureReranker],
    rerank_topk: int,
    rerank_alpha_ss: float,
    residual_mutual_topk: int,
    residual_min_sim: float,
    graph_min_confidence: float,
    cluster_backend: str,
    split_large_clusters: bool,
    split_large_cluster_ratio: float,
    split_large_cluster_min_size: int,
    split_large_cluster_threshold_delta: float,
    split_large_cluster_max_rounds: int,
    split_large_cluster_backend: str,
    small_cluster_rescue: bool,
    small_cluster_rescue_max_size: int,
    small_cluster_rescue_min_support_pairs: int,
    small_cluster_rescue_topk_pairs: int,
    small_cluster_rescue_threshold_delta: float,
    small_cluster_rescue_target_max_size: int,
    small_cluster_rescue_forbid_topk_largest: int,
    small_cluster_rescue_margin: float,
    small_cluster_rescue_conf_min: float,
    small_cluster_rescue_min_distinct_target_members: int,
    cluster_merge_average_link: bool,
    cluster_merge_max_size: int,
    cluster_merge_min_support_pairs: int,
    cluster_merge_topk_pairs: int,
    cluster_merge_threshold_delta: float,
    hdbscan_min_cluster_size: int,
    hdbscan_min_samples: int,
    small_cluster_rescue_centroid_weight: float = 0.0,
    small_cluster_rescue_centroid_min_sim: float = 0.0,
    edge_feature_normalization: str = 'robust_quantile',
    edge_weight_global_strength: float = 0.35,
    edge_weight_global_margin: float = 0.25,
    edge_weight_reciprocal: float = 0.20,
    edge_weight_local: float = 0.20,
    local_gate_threshold: float = 0.50,
    recip_only_threshold_bonus: float = 0.06,
    recip_no_local_threshold_bonus: float = 0.0,
    bridge_suppression_giant_ratio: float = 0.0,
    bridge_suppression_threshold_penalty: float = 0.0,
    bridge_suppression_overlap_max: float = 0.22,
    learn_edge_scorer: bool = False,
    edge_scorer_max_pairs: int = 60000,
    edge_scorer_min_positive_pairs: int = 64,
    edge_scorer_blend: float = 0.50,
    salamander_pair_topk: int = 12,
    secondary_backbone_topk: int = 20,
    embedding_postprocess: str = 'none',
    embedding_postprocess_dim: int = 0,
    embedding_postprocess_reg: float = 1e-4,
    embedding_fusion_mode: str = 'none',
    embedding_fusion_weight: float = 0.5,
    embedding_fusion_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    route = infer_clusters_pure_discovery(
        query_feats=np.asarray(cache['query_feats']),
        query_records=list(cache['query_records']),
        cluster_eps=float(cluster_eps),
        qe_k=int(qe_k),
        qe_alpha=float(qe_alpha),
        reranker=reranker,
        rerank_topk=int(rerank_topk),
        rerank_alpha_ss=float(rerank_alpha_ss),
        residual_mutual_topk=int(residual_mutual_topk),
        residual_min_sim=float(residual_min_sim),
        graph_min_confidence=float(graph_min_confidence),
        cluster_backend=str(cluster_backend),
        split_large_clusters=bool(split_large_clusters),
        split_large_cluster_ratio=float(split_large_cluster_ratio),
        split_large_cluster_min_size=int(split_large_cluster_min_size),
        split_large_cluster_threshold_delta=float(split_large_cluster_threshold_delta),
        split_large_cluster_max_rounds=int(split_large_cluster_max_rounds),
        split_large_cluster_backend=str(split_large_cluster_backend),
        small_cluster_rescue=bool(small_cluster_rescue),
        small_cluster_rescue_max_size=int(small_cluster_rescue_max_size),
        small_cluster_rescue_min_support_pairs=int(small_cluster_rescue_min_support_pairs),
        small_cluster_rescue_topk_pairs=int(small_cluster_rescue_topk_pairs),
        small_cluster_rescue_threshold_delta=float(small_cluster_rescue_threshold_delta),
        small_cluster_rescue_target_max_size=int(small_cluster_rescue_target_max_size),
        small_cluster_rescue_forbid_topk_largest=int(small_cluster_rescue_forbid_topk_largest),
        small_cluster_rescue_margin=float(small_cluster_rescue_margin),
        small_cluster_rescue_conf_min=float(small_cluster_rescue_conf_min),
        small_cluster_rescue_min_distinct_target_members=int(small_cluster_rescue_min_distinct_target_members),
        small_cluster_rescue_centroid_weight=float(small_cluster_rescue_centroid_weight),
        small_cluster_rescue_centroid_min_sim=float(small_cluster_rescue_centroid_min_sim),
        cluster_merge_average_link=bool(cluster_merge_average_link),
        cluster_merge_max_size=int(cluster_merge_max_size),
        cluster_merge_min_support_pairs=int(cluster_merge_min_support_pairs),
        cluster_merge_topk_pairs=int(cluster_merge_topk_pairs),
        cluster_merge_threshold_delta=float(cluster_merge_threshold_delta),
        hdbscan_min_cluster_size=int(hdbscan_min_cluster_size),
        hdbscan_min_samples=int(hdbscan_min_samples),
        edge_feature_normalization=str(edge_feature_normalization),
        edge_weight_global_strength=float(edge_weight_global_strength),
        edge_weight_global_margin=float(edge_weight_global_margin),
        edge_weight_reciprocal=float(edge_weight_reciprocal),
        edge_weight_local=float(edge_weight_local),
        local_gate_threshold=float(local_gate_threshold),
        recip_only_threshold_bonus=float(recip_only_threshold_bonus),
        recip_no_local_threshold_bonus=float(recip_no_local_threshold_bonus),
        bridge_suppression_giant_ratio=float(bridge_suppression_giant_ratio),
        bridge_suppression_threshold_penalty=float(bridge_suppression_threshold_penalty),
        bridge_suppression_overlap_max=float(bridge_suppression_overlap_max),
        learn_edge_scorer=bool(learn_edge_scorer),
        edge_scorer_max_pairs=int(edge_scorer_max_pairs),
        edge_scorer_min_positive_pairs=int(edge_scorer_min_positive_pairs),
        edge_scorer_blend=float(edge_scorer_blend),
        pair_descriptor_cache=cache.get('pair_descriptor_cache'),
        salamander_pair_topk=int(salamander_pair_topk),
        secondary_query_feats=cache.get('secondary_query_feats'),
        secondary_backbone_topk=int(secondary_backbone_topk),
        embedding_postprocess=str(embedding_postprocess),
        embedding_postprocess_dim=int(embedding_postprocess_dim),
        embedding_postprocess_reg=float(embedding_postprocess_reg),
        embedding_fusion_mode=str(embedding_fusion_mode),
        embedding_fusion_weight=float(embedding_fusion_weight),
        embedding_fusion_state=embedding_fusion_state,
        gt_labels=np.asarray(cache['gt_labels']),
    )
    gt_labels = np.asarray(cache['gt_labels'])
    final_labels = np.asarray(route['final_labels'])
    ari_all = float(adjusted_rand_score(gt_labels, final_labels)) if gt_labels.size > 0 else float('nan')
    metrics = {
        'ari_all': float(ari_all),
        'ari_residual': float(ari_all),
        'residual_count': int(len(gt_labels)),
        'cluster_eps': float(cluster_eps),
        'qe_k': int(qe_k),
        'cluster_backend': str(cluster_backend),
        'embedding_postprocess': str(route.get('embedding_postprocess', embedding_postprocess)),
        'embedding_postprocess_dim': int(route.get('embedding_postprocess_dim', int(embedding_postprocess_dim))),
        'embedding_fusion_mode': str(route.get('embedding_fusion_mode', embedding_fusion_mode)),
        'embedding_fusion_weight': float(route.get('embedding_fusion_weight', float(embedding_fusion_weight))),
        'embedding_fusion_trainable': float(route.get('embedding_fusion_trainable', 0.0)),
        'sample_sample_pairs': int(getattr(route.get('ss_rerank_stats'), 'sample_sample_pairs', 0)) if route.get('ss_rerank_stats') is not None else 0,
        'avg_local_calls_residual': float(getattr(route.get('ss_rerank_stats'), 'avg_local_calls_per_sample', 0.0)) if route.get('ss_rerank_stats') is not None else 0.0,
        'kept_residual_pairs': int(route.get('kept_pairs', 0)),
        'cluster_count': int(route.get('cluster_count', 0)),
        'cluster_size_p10': float(route.get('cluster_size_p10', float('nan'))),
        'cluster_size_p50': float(route.get('cluster_size_p50', float('nan'))),
        'cluster_size_p90': float(route.get('cluster_size_p90', float('nan'))),
        'largest_cluster_ratio': float(route.get('largest_cluster_ratio', float('nan'))),
        'largest_clusters_topk': str(route.get('largest_clusters_topk', '')),
        'sim_top1_p10': float(route.get('sim_top1_p10', float('nan'))),
        'sim_top1_p50': float(route.get('sim_top1_p50', float('nan'))),
        'sim_top1_p90': float(route.get('sim_top1_p90', float('nan'))),
        'edge_keep_ratio': float(route.get('edge_keep_ratio', float('nan'))),
        'high_confidence_edge_ratio': float(route.get('high_confidence_edge_ratio', float('nan'))),
        'mean_adaptive_alpha_ss': float(route.get('mean_adaptive_alpha_ss', float('nan'))),
        'local_supported_edge_ratio': float(route.get('local_supported_edge_ratio', float('nan'))),
        'local_nonzero_ratio': float(route.get('local_nonzero_ratio', float('nan'))),
        'local_evaluated_ratio': float(route.get('local_evaluated_ratio', float('nan'))),
        'local_positive_ratio_all': float(route.get('local_positive_ratio_all', float('nan'))),
        'local_positive_ratio_eval': float(route.get('local_positive_ratio_eval', float('nan'))),
        'local_raw_p50': float(route.get('local_raw_p50', float('nan'))),
        'local_raw_p90': float(route.get('local_raw_p90', float('nan'))),
        'local_raw_max': float(route.get('local_raw_max', float('nan'))),
        'local_raw_gt_050_ratio': float(route.get('local_raw_gt_050_ratio', float('nan'))),
        'local_raw_gt_055_ratio': float(route.get('local_raw_gt_055_ratio', float('nan'))),
        'local_raw_gt_060_ratio': float(route.get('local_raw_gt_060_ratio', float('nan'))),
        'margin_gate_ratio': float(route.get('margin_gate_ratio', float('nan'))),
        'strong_margin_gate_ratio': float(route.get('strong_margin_gate_ratio', float('nan'))),
        'strength_gate_ratio': float(route.get('strength_gate_ratio', float('nan'))),
        'reciprocal_margin_gate_ratio': float(route.get('reciprocal_margin_gate_ratio', float('nan'))),
        'reciprocal_overlap_gate_ratio': float(route.get('reciprocal_overlap_gate_ratio', float('nan'))),
        'reciprocal_core_gate_ratio': float(route.get('reciprocal_core_gate_ratio', float('nan'))),
        'safe_degree_pair_ratio': float(route.get('safe_degree_pair_ratio', float('nan'))),
        'high_degree_node_ratio': float(route.get('high_degree_node_ratio', float('nan'))),
        'high_degree_threshold': float(route.get('high_degree_threshold', float('nan'))),
        'reciprocal_gate_ratio': float(route.get('reciprocal_gate_ratio', float('nan'))),
        'local_gate_ratio': float(route.get('local_gate_ratio', float('nan'))),
        'overlap_gate_ratio': float(route.get('overlap_gate_ratio', float('nan'))),
        'global_only_gate_ratio': float(route.get('global_only_gate_ratio', float('nan'))),
        'reciprocal_nonzero_ratio': float(route.get('reciprocal_nonzero_ratio', float('nan'))),
        'reciprocal_pair_count': float(route.get('reciprocal_pair_count', float('nan'))),
        'kept_reciprocal_ratio': float(route.get('kept_reciprocal_ratio', float('nan'))),
        'kept_local_ratio': float(route.get('kept_local_ratio', float('nan'))),
        'kept_global_only_ratio': float(route.get('kept_global_only_ratio', float('nan'))),
        'kept_overlap_ratio': float(route.get('kept_overlap_ratio', float('nan'))),
        'kept_multi_evidence_ratio': float(route.get('kept_multi_evidence_ratio', float('nan'))),
        'local_score_p50': float(route.get('local_score_p50', float('nan'))),
        'local_score_p90': float(route.get('local_score_p90', float('nan'))),
        'local_score_max': float(route.get('local_score_max', float('nan'))),
        'kept_degree_p50': float(route.get('kept_degree_p50', float('nan'))),
        'kept_degree_p90': float(route.get('kept_degree_p90', float('nan'))),
        'prekeep_degree_p50': float(route.get('prekeep_degree_p50', float('nan'))),
        'prekeep_degree_p90': float(route.get('prekeep_degree_p90', float('nan'))),
        'kept_high_degree_pair_ratio': float(route.get('kept_high_degree_pair_ratio', float('nan'))),
        'isolated_keep_ratio': float(route.get('isolated_keep_ratio', float('nan'))),
        'neighbor_overlap_p50': float(route.get('neighbor_overlap_p50', float('nan'))),
        'neighbor_overlap_p90': float(route.get('neighbor_overlap_p90', float('nan'))),
        'threshold_edge_ratio': float(route.get('threshold_edge_ratio', float('nan'))),
        'threshold_degree_p50': float(route.get('threshold_degree_p50', float('nan'))),
        'threshold_degree_p90': float(route.get('threshold_degree_p90', float('nan'))),
        'threshold_isolated_ratio': float(route.get('threshold_isolated_ratio', float('nan'))),
        'threshold_component_count': float(route.get('threshold_component_count', float('nan'))),
        'giant_component_ratio': float(route.get('giant_component_ratio', float('nan'))),
        'giant_keep_edge_ratio': float(route.get('giant_keep_edge_ratio', float('nan'))),
        'giant_global_only_ratio': float(route.get('giant_global_only_ratio', float('nan'))),
        'giant_local_ratio': float(route.get('giant_local_ratio', float('nan'))),
        'giant_reciprocal_ratio': float(route.get('giant_reciprocal_ratio', float('nan'))),
        'giant_multi_evidence_ratio': float(route.get('giant_multi_evidence_ratio', float('nan'))),
        'boundary_keep_edge_ratio': float(route.get('boundary_keep_edge_ratio', float('nan'))),
        'boundary_global_only_ratio': float(route.get('boundary_global_only_ratio', float('nan'))),
        'boundary_local_ratio': float(route.get('boundary_local_ratio', float('nan'))),
        'boundary_reciprocal_ratio': float(route.get('boundary_reciprocal_ratio', float('nan'))),
        'boundary_multi_evidence_ratio': float(route.get('boundary_multi_evidence_ratio', float('nan'))),
        'bucket_reciprocal_only_ratio': float(route.get('bucket_reciprocal_only_ratio', float('nan'))),
        'bucket_reciprocal_no_local_ratio': float(route.get('bucket_reciprocal_no_local_ratio', float('nan'))),
        'bucket_reciprocal_local_ratio': float(route.get('bucket_reciprocal_local_ratio', float('nan'))),
        'bucket_local_only_ratio': float(route.get('bucket_local_only_ratio', float('nan'))),
        'bucket_global_only_ratio': float(route.get('bucket_global_only_ratio', float('nan'))),
        'bucket_high_degree_ratio': float(route.get('bucket_high_degree_ratio', float('nan'))),
        'bucket_boundary_ratio': float(route.get('bucket_boundary_ratio', float('nan'))),
        'role_giant_interior_ratio': float(route.get('role_giant_interior_ratio', float('nan'))),
        'role_giant_boundary_ratio': float(route.get('role_giant_boundary_ratio', float('nan'))),
        'role_non_giant_interior_ratio': float(route.get('role_non_giant_interior_ratio', float('nan'))),
        'giant_confidence_p50': float(route.get('giant_confidence_p50', float('nan'))),
        'giant_confidence_p90': float(route.get('giant_confidence_p90', float('nan'))),
        'boundary_confidence_p50': float(route.get('boundary_confidence_p50', float('nan'))),
        'boundary_confidence_p90': float(route.get('boundary_confidence_p90', float('nan'))),
        'val_edge_precision_all': float(route.get('val_edge_precision_all', float('nan'))),
        'val_edge_precision_reciprocal_only': float(route.get('val_edge_precision_reciprocal_only', float('nan'))),
        'val_edge_precision_reciprocal_no_local': float(route.get('val_edge_precision_reciprocal_no_local', float('nan'))),
        'val_edge_precision_reciprocal_local': float(route.get('val_edge_precision_reciprocal_local', float('nan'))),
        'val_edge_precision_local_only': float(route.get('val_edge_precision_local_only', float('nan'))),
        'val_edge_precision_global_only': float(route.get('val_edge_precision_global_only', float('nan'))),
        'val_edge_precision_high_degree': float(route.get('val_edge_precision_high_degree', float('nan'))),
        'val_edge_precision_boundary': float(route.get('val_edge_precision_boundary', float('nan'))),
        'global_margin_p50': float(route.get('global_margin_p50', float('nan'))),
        'global_margin_p90': float(route.get('global_margin_p90', float('nan'))),
        'reciprocal_support_p50': float(route.get('reciprocal_support_p50', float('nan'))),
        'reciprocal_support_p90': float(route.get('reciprocal_support_p90', float('nan'))),
        'large_split_count_before': int(route.get('large_split_count_before', 0)),
        'large_split_count_after': int(route.get('large_split_count_after', 0)),
        'large_split_applied_clusters': int(route.get('large_split_applied_clusters', 0)),
        'large_split_rounds': int(route.get('large_split_rounds', 0)),
        'large_split_trigger_size': int(route.get('large_split_trigger_size', 0)),
        'large_split_backend': str(route.get('large_split_backend', '')),
        'small_cluster_rescue_count_before': int(route.get('small_cluster_rescue_count_before', 0)),
        'small_cluster_rescue_count_after': int(route.get('small_cluster_rescue_count_after', 0)),
        'small_cluster_rescue_candidate_count': int(route.get('small_cluster_rescue_candidate_count', 0)),
        'small_cluster_rescue_merged': int(route.get('small_cluster_rescue_merged', 0)),
        'small_cluster_rescue_threshold': float(route.get('small_cluster_rescue_threshold', float('nan'))),
        'small_cluster_rescue_target_max_size': int(route.get('small_cluster_rescue_target_max_size', 0)),
        'small_cluster_rescue_forbid_topk_largest': int(route.get('small_cluster_rescue_forbid_topk_largest', 0)),
        'small_cluster_rescue_margin': float(route.get('small_cluster_rescue_margin', float('nan'))),
        'small_cluster_rescue_conf_min': float(route.get('small_cluster_rescue_conf_min', float('nan'))),
        'small_cluster_rescue_min_distinct_target_members': int(route.get('small_cluster_rescue_min_distinct_target_members', 0)),
        'small_cluster_rescue_centroid_weight': float(route.get('small_cluster_rescue_centroid_weight', float('nan'))),
        'small_cluster_rescue_centroid_min_sim': float(route.get('small_cluster_rescue_centroid_min_sim', float('nan'))),
        'small_cluster_rescue_reject_large_target': int(route.get('small_cluster_rescue_reject_large_target', 0)),
        'small_cluster_rescue_reject_support': int(route.get('small_cluster_rescue_reject_support', 0)),
        'small_cluster_rescue_reject_target_members': int(route.get('small_cluster_rescue_reject_target_members', 0)),
        'small_cluster_rescue_reject_conf': int(route.get('small_cluster_rescue_reject_conf', 0)),
        'small_cluster_rescue_reject_margin': int(route.get('small_cluster_rescue_reject_margin', 0)),
        'small_cluster_rescue_reject_centroid': int(route.get('small_cluster_rescue_reject_centroid', 0)),
        'micro_cluster_count_before': int(route.get('micro_cluster_count_before', 0)),
        'micro_cluster_count_after': int(route.get('micro_cluster_count_after', 0)),
        'micro_cluster_candidate_count': int(route.get('micro_cluster_candidate_count', 0)),
        'micro_cluster_merge_pairs': int(route.get('micro_cluster_merge_pairs', 0)),
        'micro_cluster_merge_threshold': float(route.get('micro_cluster_merge_threshold', float('nan'))),
        'eval_hflip_tta_enabled': float(cache.get('embedding_debug', {}).get('eval_hflip_tta_enabled', 0.0)),
        'hflip_feat_cos_p50': float(cache.get('embedding_debug', {}).get('hflip_feat_cos_p50', float('nan'))),
        'hflip_feat_cos_p90': float(cache.get('embedding_debug', {}).get('hflip_feat_cos_p90', float('nan'))),
        'hflip_top1_orig_p50': float(cache.get('embedding_debug', {}).get('hflip_top1_orig_p50', float('nan'))),
        'hflip_top1_orig_p90': float(cache.get('embedding_debug', {}).get('hflip_top1_orig_p90', float('nan'))),
        'hflip_top1_fused_p50': float(cache.get('embedding_debug', {}).get('hflip_top1_fused_p50', float('nan'))),
        'hflip_top1_fused_p90': float(cache.get('embedding_debug', {}).get('hflip_top1_fused_p90', float('nan'))),
        'hflip_top1_gain_p50': float(cache.get('embedding_debug', {}).get('hflip_top1_gain_p50', float('nan'))),
        'hflip_top1_gain_p90': float(cache.get('embedding_debug', {}).get('hflip_top1_gain_p90', float('nan'))),
    }
    metrics.update(_compute_ari_structure_diagnostics(gt_labels, final_labels))
    metrics['selection_score'] = float(metrics['ari_all'])
    return metrics


def tune_discovery_params_from_validation(
    cache: Mapping[str, Any],
    reranker: Optional[LocalFeatureReranker],
    eps_values: Sequence[float],
    k_candidates: Sequence[int],
    cluster_backend_values: Sequence[str],
    args,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    tqdm_enabled = not bool(getattr(args, 'disable_tqdm', False))
    print('   [discovery tune] searching backend + residual eps/qe_k...')
    total = len(cluster_backend_values) * len(k_candidates) * len(eps_values)
    bar = _make_tqdm(total=total, desc='discovery tune', enabled=tqdm_enabled)
    best_metrics: Optional[Dict[str, Any]] = None
    best_params: Optional[Dict[str, Any]] = None
    for backend in cluster_backend_values:
        for k in k_candidates:
            for eps in eps_values:
                metrics = compute_pure_discovery_val_metrics_from_cache(
                    cache=cache,
                    cluster_eps=float(eps),
                    qe_k=int(k),
                    qe_alpha=float(args.qe_alpha),
                    reranker=reranker,
                    rerank_topk=int(args.rerank_topk),
                    rerank_alpha_ss=float(args.rerank_alpha_ss),
                    residual_mutual_topk=int(args.residual_mutual_topk),
                    residual_min_sim=float(args.residual_min_sim),
                    graph_min_confidence=float(args.graph_min_confidence),
                    cluster_backend=str(backend),
                    split_large_clusters=bool(args.split_large_clusters),
                    split_large_cluster_ratio=float(args.split_large_cluster_ratio),
                    split_large_cluster_min_size=int(args.split_large_cluster_min_size),
                    split_large_cluster_threshold_delta=float(args.split_large_cluster_threshold_delta),
                    split_large_cluster_max_rounds=int(args.split_large_cluster_max_rounds),
                    split_large_cluster_backend=str(args.split_large_cluster_backend),
                    small_cluster_rescue=bool(args.small_cluster_rescue),
                    small_cluster_rescue_max_size=int(args.small_cluster_rescue_max_size),
                    small_cluster_rescue_min_support_pairs=int(args.small_cluster_rescue_min_support_pairs),
                    small_cluster_rescue_topk_pairs=int(args.small_cluster_rescue_topk_pairs),
                    small_cluster_rescue_threshold_delta=float(args.small_cluster_rescue_threshold_delta),
                    small_cluster_rescue_target_max_size=int(getattr(args, 'small_cluster_rescue_target_max_size', 0)),
                    small_cluster_rescue_forbid_topk_largest=int(getattr(args, 'small_cluster_rescue_forbid_topk_largest', 0)),
                    small_cluster_rescue_margin=float(getattr(args, 'small_cluster_rescue_margin', 0.0)),
                    small_cluster_rescue_conf_min=float(getattr(args, 'small_cluster_rescue_conf_min', 0.0)),
                    small_cluster_rescue_min_distinct_target_members=int(getattr(args, 'small_cluster_rescue_min_distinct_target_members', 1)),
                    small_cluster_rescue_centroid_weight=float(getattr(args, 'small_cluster_rescue_centroid_weight', 0.0)),
                    small_cluster_rescue_centroid_min_sim=float(getattr(args, 'small_cluster_rescue_centroid_min_sim', 0.0)),
                    cluster_merge_average_link=bool(args.cluster_merge_average_link),
                    cluster_merge_max_size=int(args.cluster_merge_max_size),
                    cluster_merge_min_support_pairs=int(args.cluster_merge_min_support_pairs),
                    cluster_merge_topk_pairs=int(args.cluster_merge_topk_pairs),
                    cluster_merge_threshold_delta=float(args.cluster_merge_threshold_delta),
                    hdbscan_min_cluster_size=int(args.discovery_hdbscan_min_cluster_size),
                    hdbscan_min_samples=int(args.discovery_hdbscan_min_samples),
                    edge_feature_normalization=str(args.edge_feature_normalization),
                    edge_weight_global_strength=float(args.edge_weight_global_strength),
                    edge_weight_global_margin=float(args.edge_weight_global_margin),
                    edge_weight_reciprocal=float(args.edge_weight_reciprocal),
                    edge_weight_local=float(args.edge_weight_local),
                    local_gate_threshold=float(getattr(args, 'local_gate_threshold', 0.50)),
                    recip_only_threshold_bonus=float(args.recip_only_threshold_bonus),
                    recip_no_local_threshold_bonus=float(getattr(args, 'recip_no_local_threshold_bonus', 0.0)),
                    bridge_suppression_giant_ratio=float(getattr(args, 'bridge_suppression_giant_ratio', 0.0)),
                    bridge_suppression_threshold_penalty=float(getattr(args, 'bridge_suppression_threshold_penalty', 0.0)),
                    bridge_suppression_overlap_max=float(getattr(args, 'bridge_suppression_overlap_max', 0.22)),
                    learn_edge_scorer=bool(args.learn_edge_scorer),
                    edge_scorer_max_pairs=int(args.edge_scorer_max_pairs),
                    edge_scorer_min_positive_pairs=int(args.edge_scorer_min_positive_pairs),
                    edge_scorer_blend=float(args.edge_scorer_blend),
                    salamander_pair_topk=int(getattr(args, 'salamander_pair_topk', 12)),
                    secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
                    embedding_postprocess=str(getattr(args, 'embedding_postprocess', 'none')),
                    embedding_postprocess_dim=int(getattr(args, 'embedding_postprocess_dim', 0)),
                    embedding_postprocess_reg=float(getattr(args, 'embedding_postprocess_reg', 1e-4)),
                    embedding_fusion_mode=str(getattr(args, 'embedding_fusion_mode', 'none')),
                    embedding_fusion_weight=float(getattr(args, 'embedding_fusion_weight', 0.5)),
                )
                print(
                    f'      backend={_display_cluster_backend_name(backend):>20s}, k={int(k):2d}, eps={float(eps):.3f} '
                    f'-> ARI_all={metrics["ari_all"]:.4f}, cluster_ari={metrics["ari_residual"]:.4f}, '
                    f'split={metrics["split_rate"]:.4f}, merge={metrics["merge_rate"]:.4f}, '
                    f'singleton={metrics["singleton_ratio"]:.4f}, singleton_cluster={metrics["singleton_cluster_ratio"]:.4f}, '
                    f'largest_ratio={metrics["largest_cluster_ratio"]:.4f}'
                )
                _write_v4_log(
                    args,
                    str(getattr(args, '_active_dataset_name', 'unknown')),
                    (
                        f'TuneCandidate backend={_display_cluster_backend_name(backend)}, qe_k={int(k)}, eps={float(eps):.3f}, '
                        f'ARI_all={metrics["ari_all"]:.4f}, cluster_ari={metrics["ari_residual"]:.4f}, '
                        f'split={metrics["split_rate"]:.4f}, merge={metrics["merge_rate"]:.4f}, '
                        f'singleton={metrics["singleton_ratio"]:.4f}, singleton_cluster={metrics["singleton_cluster_ratio"]:.4f}, '
                        f'largest_ratio={metrics["largest_cluster_ratio"]:.4f}, '
                        f'clusters={metrics["cluster_count"]}, kept_pairs={metrics["kept_residual_pairs"]}, '
                        f'edge_keep_ratio={metrics["edge_keep_ratio"]:.4f}, giant_component_ratio={metrics["giant_component_ratio"]:.4f}'
                    ),
                )
                if bar is not None:
                    bar.update(1)
                if best_metrics is None or _discovery_selection_key(metrics, args) > _discovery_selection_key(best_metrics, args):
                    best_metrics = metrics
                    best_params = {
                        'cluster_backend': str(backend),
                        'cluster_eps': float(eps),
                        'qe_k': int(k),
                    }
    if bar is not None:
        bar.close()
    if best_metrics is None or best_params is None:
        fallback_backend = str(cluster_backend_values[0]) if cluster_backend_values else 'connected_components'
        fallback_k = int(k_candidates[0]) if k_candidates else 0
        fallback_eps = float(eps_values[0])
        best_params = {
            'cluster_backend': fallback_backend,
            'cluster_eps': fallback_eps,
            'qe_k': fallback_k,
        }
        best_metrics = compute_pure_discovery_val_metrics_from_cache(
            cache=cache,
            cluster_eps=fallback_eps,
            qe_k=fallback_k,
            qe_alpha=float(args.qe_alpha),
            reranker=reranker,
            rerank_topk=int(args.rerank_topk),
            rerank_alpha_ss=float(args.rerank_alpha_ss),
            residual_mutual_topk=int(args.residual_mutual_topk),
            residual_min_sim=float(args.residual_min_sim),
            graph_min_confidence=float(args.graph_min_confidence),
            cluster_backend=fallback_backend,
            split_large_clusters=bool(args.split_large_clusters),
            split_large_cluster_ratio=float(args.split_large_cluster_ratio),
            split_large_cluster_min_size=int(args.split_large_cluster_min_size),
            split_large_cluster_threshold_delta=float(args.split_large_cluster_threshold_delta),
            split_large_cluster_max_rounds=int(args.split_large_cluster_max_rounds),
            split_large_cluster_backend=str(args.split_large_cluster_backend),
            small_cluster_rescue=bool(args.small_cluster_rescue),
            small_cluster_rescue_max_size=int(args.small_cluster_rescue_max_size),
            small_cluster_rescue_min_support_pairs=int(args.small_cluster_rescue_min_support_pairs),
            small_cluster_rescue_topk_pairs=int(args.small_cluster_rescue_topk_pairs),
            small_cluster_rescue_threshold_delta=float(args.small_cluster_rescue_threshold_delta),
            small_cluster_rescue_target_max_size=int(getattr(args, 'small_cluster_rescue_target_max_size', 0)),
            small_cluster_rescue_forbid_topk_largest=int(getattr(args, 'small_cluster_rescue_forbid_topk_largest', 0)),
            small_cluster_rescue_margin=float(getattr(args, 'small_cluster_rescue_margin', 0.0)),
            small_cluster_rescue_conf_min=float(getattr(args, 'small_cluster_rescue_conf_min', 0.0)),
            small_cluster_rescue_min_distinct_target_members=int(getattr(args, 'small_cluster_rescue_min_distinct_target_members', 1)),
            small_cluster_rescue_centroid_weight=float(getattr(args, 'small_cluster_rescue_centroid_weight', 0.0)),
            small_cluster_rescue_centroid_min_sim=float(getattr(args, 'small_cluster_rescue_centroid_min_sim', 0.0)),
            cluster_merge_average_link=bool(args.cluster_merge_average_link),
            cluster_merge_max_size=int(args.cluster_merge_max_size),
            cluster_merge_min_support_pairs=int(args.cluster_merge_min_support_pairs),
            cluster_merge_topk_pairs=int(args.cluster_merge_topk_pairs),
            cluster_merge_threshold_delta=float(args.cluster_merge_threshold_delta),
            hdbscan_min_cluster_size=int(args.discovery_hdbscan_min_cluster_size),
            hdbscan_min_samples=int(args.discovery_hdbscan_min_samples),
            edge_feature_normalization=str(args.edge_feature_normalization),
            edge_weight_global_strength=float(args.edge_weight_global_strength),
            edge_weight_global_margin=float(args.edge_weight_global_margin),
            edge_weight_reciprocal=float(args.edge_weight_reciprocal),
            edge_weight_local=float(args.edge_weight_local),
            local_gate_threshold=float(getattr(args, 'local_gate_threshold', 0.50)),
            recip_only_threshold_bonus=float(args.recip_only_threshold_bonus),
            recip_no_local_threshold_bonus=float(getattr(args, 'recip_no_local_threshold_bonus', 0.0)),
            bridge_suppression_giant_ratio=float(getattr(args, 'bridge_suppression_giant_ratio', 0.0)),
            bridge_suppression_threshold_penalty=float(getattr(args, 'bridge_suppression_threshold_penalty', 0.0)),
            bridge_suppression_overlap_max=float(getattr(args, 'bridge_suppression_overlap_max', 0.22)),
            learn_edge_scorer=bool(args.learn_edge_scorer),
            edge_scorer_max_pairs=int(args.edge_scorer_max_pairs),
            edge_scorer_min_positive_pairs=int(args.edge_scorer_min_positive_pairs),
            edge_scorer_blend=float(args.edge_scorer_blend),
            salamander_pair_topk=int(getattr(args, 'salamander_pair_topk', 12)),
            secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
            embedding_postprocess=str(getattr(args, 'embedding_postprocess', 'none')),
            embedding_postprocess_dim=int(getattr(args, 'embedding_postprocess_dim', 0)),
            embedding_postprocess_reg=float(getattr(args, 'embedding_postprocess_reg', 1e-4)),
            embedding_fusion_mode=str(getattr(args, 'embedding_fusion_mode', 'none')),
            embedding_fusion_weight=float(getattr(args, 'embedding_fusion_weight', 0.5)),
        )
    return best_params, best_metrics


def generate_test_clusters_pure_discovery(
    encoder: torch.nn.Module,
    dataset_full,
    dataset_name: str,
    transform,
    args,
    cluster_eps: float,
    qe_k: int,
    cluster_backend: str = 'connected_components',
    learned_edge_scorer: Optional[Mapping[str, Any]] = None,
    prototype_memory: Optional[PrototypeMemory] = None,
    embedding_fusion_state: Optional[Mapping[str, Any]] = None,
    prototype_memory_fused: bool = False,
    image_preprocess=None,
) -> None:
    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    if len(test_ds) == 0:
        print(f'  No test samples for {dataset_name}, skipping pure discovery')
        return
    identity_encoder = IdentityLabelEncoder(dataset_full.metadata['identity'])
    test_feats, _, _, test_embedding_debug = _extract_dataset_embeddings_with_debug(
        encoder=encoder,
        wl_dataset=test_ds,
        transform=transform,
        identity_encoder=identity_encoder,
        image_preprocess=image_preprocess,
        device=args.device,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        seed=int(args.seed),
        eval_hflip_tta=bool(getattr(args, 'eval_hflip_tta', False)),
    )
    test_records = _metadata_to_records(test_ds.metadata)
    test_pair_descriptor_cache = None
    if bool(getattr(args, 'salamander_pair_verifier', False)) and str(dataset_name) == 'SalamanderID2025':
        print('      [test discovery] computing Salamander pair descriptors...')
        test_pair_descriptor_cache = _compute_salamander_pair_descriptor_cache(
            test_ds,
            image_preprocess,
            image_size=int(getattr(args, 'salamander_pair_image_size', 96)),
        )
    test_secondary_query_feats = None
    if _resolve_secondary_backbone_model_name(str(getattr(args, 'secondary_backbone', 'none'))):
        print(f'      [test discovery] extracting secondary backbone={getattr(args, "secondary_backbone", "none")} features...')
        test_secondary_query_feats = _extract_secondary_backbone_features(
            test_ds,
            image_preprocess,
            backbone_variant=str(getattr(args, 'secondary_backbone', 'none')),
            device=str(args.device),
            batch_size=int(getattr(args, 'secondary_backbone_batch_size', 16)),
            apply_image_preprocess=bool(getattr(args, 'secondary_backbone_apply_preprocess', False)),
        )
    test_feats = _fuse_embedding_features(
        test_feats,
        test_secondary_query_feats,
        mode=str(getattr(args, 'embedding_fusion_mode', 'none')),
        secondary_weight=float(getattr(args, 'embedding_fusion_weight', 0.5)),
        fusion_state=embedding_fusion_state,
    )
    postprocess_state = _fit_embedding_postprocess_state(
        np.asarray(test_feats, dtype=np.float32),
        mode=str(getattr(args, 'embedding_postprocess', 'none')),
        output_dim=int(getattr(args, 'embedding_postprocess_dim', 0)),
        reg=float(getattr(args, 'embedding_postprocess_reg', 1e-4)),
    )
    test_feats = _apply_embedding_postprocess(test_feats, postprocess_state)
    feats_qe = query_expansion(test_feats, k=int(qe_k), alpha=float(args.qe_alpha))
    attach_mask = np.zeros((len(test_ds),), dtype=bool)
    attached_proto_labels = np.full((len(test_ds),), -1, dtype=int)
    proto_sim_all = np.zeros((len(test_ds), 0), dtype=np.float32)
    proto_labels_np = np.zeros((0,), dtype=int)
    fusion_mode = str(getattr(args, 'embedding_fusion_mode', 'none')).strip().lower()
    prototype_attach_enabled = bool(getattr(args, 'hybrid_prototype_route', False)) and prototype_memory is not None
    if prototype_attach_enabled and fusion_mode != 'none' and not bool(prototype_memory_fused):
        print(f'      [test discovery] disabling prototype attach because embedding fusion mode={fusion_mode} has no prototype-space fusion')
        prototype_attach_enabled = False
    if prototype_attach_enabled:
        attach_mask, attached_proto_labels, proto_sim_all = _prototype_attach_mask(
            feats_qe,
            prototype_memory,
            attach_threshold=float(getattr(args, 'hybrid_prototype_threshold', 0.68)),
            attach_margin=float(getattr(args, 'hybrid_prototype_margin', 0.08)),
            embedding_postprocess_state=postprocess_state,
        )
        if proto_sim_all.shape[1] > 0:
            _, proto_labels_t = prototype_memory.normalized_prototypes()
            proto_labels_np = proto_labels_t.detach().cpu().numpy().astype(int)
    proto_attach_debug: Dict[str, float] = {
        'proto_top1_p50': float('nan'),
        'proto_top1_p90': float('nan'),
        'proto_margin_p50': float('nan'),
        'proto_margin_p90': float('nan'),
        'proto_reject_threshold_ratio': float('nan'),
        'proto_reject_margin_ratio': float('nan'),
    }
    if proto_sim_all.ndim == 2 and proto_sim_all.shape[1] > 0 and proto_sim_all.shape[0] > 0:
        if proto_sim_all.shape[1] == 1:
            top1 = proto_sim_all[:, 0].astype(np.float32)
            top2 = np.full_like(top1, -1.0, dtype=np.float32)
        else:
            order = np.argsort(proto_sim_all, axis=1)
            top1 = proto_sim_all[np.arange(proto_sim_all.shape[0]), order[:, -1]].astype(np.float32)
            top2 = proto_sim_all[np.arange(proto_sim_all.shape[0]), order[:, -2]].astype(np.float32)
        margins = (top1 - top2).astype(np.float32)
        attach_threshold = float(getattr(args, 'hybrid_prototype_threshold', 0.68))
        attach_margin = float(getattr(args, 'hybrid_prototype_margin', 0.08))
        proto_attach_debug.update(
            {
                'proto_top1_p50': _safe_percentile(top1, 50),
                'proto_top1_p90': _safe_percentile(top1, 90),
                'proto_margin_p50': _safe_percentile(margins, 50),
                'proto_margin_p90': _safe_percentile(margins, 90),
                'proto_reject_threshold_ratio': float(np.mean(top1 < attach_threshold)),
                'proto_reject_margin_ratio': float(np.mean(margins < attach_margin)),
            }
        )
    residual_idx = np.where(~attach_mask)[0]
    residual_feats_qe = feats_qe[residual_idx] if residual_idx.size > 0 else np.zeros((0, feats_qe.shape[1]), dtype=np.float32)
    residual_records = [test_records[int(i)] for i in residual_idx.tolist()] if residual_idx.size > 0 else []
    proto_namespace_offset = int(np.max(proto_labels_np)) + 1 if proto_labels_np.size > 0 else 0
    sim_ss = residual_feats_qe.dot(residual_feats_qe.T) if residual_idx.size > 0 else np.zeros((0, 0), dtype=np.float32)
    sim_ss_global = np.asarray(sim_ss, dtype=np.float32).copy()
    reranker = LocalFeatureReranker(
        root=args.root,
        device=args.device,
        backend=args.rerank_backend,
        image_size=int(args.rerank_image_size),
        min_matches=int(args.rerank_min_matches),
        disable_cache=bool(args.rerank_disable_cache),
    )
    ss_stats = None
    local_sim_ss = None
    kept_pairs = 0
    if reranker.is_enabled() and residual_idx.size > 0:
        sim_ss, ss_stats = fuse_similarity_with_local_rerank(
            sim_ss,
            sample_records=residual_records,
            proto_labels=[],
            exemplar_bank=None,
            reranker=reranker,
            topk=int(args.rerank_topk),
            topid=0,
            alpha_ss=float(args.rerank_alpha_ss),
            alpha_id=0.0,
            enable_identity=False,
        )
        local_sim_ss = getattr(ss_stats, 'sample_sample_local_scores', None)
    residual_pair_descriptor_cache = None
    if test_pair_descriptor_cache is not None and residual_idx.size > 0:
        residual_pair_descriptor_cache = {
            key: np.asarray(value, dtype=np.float32)[residual_idx]
            for key, value in test_pair_descriptor_cache.items()
        }
    residual_secondary_query_feats = None
    if test_secondary_query_feats is not None and residual_idx.size > 0:
        residual_secondary_query_feats = np.asarray(test_secondary_query_feats, dtype=np.float32)[residual_idx]
    pair_aux_evidence = _merge_pair_aux_evidence(
        _build_salamander_pair_aux_evidence(
            sim_ss_global,
            residual_pair_descriptor_cache,
            topk=int(getattr(args, 'salamander_pair_topk', 12)),
        ),
        _build_secondary_backbone_pair_aux_evidence(
            sim_ss_global,
            residual_secondary_query_feats,
            topk=int(getattr(args, 'secondary_backbone_topk', 20)),
        ),
    )
    edge_evidence = build_edge_evidence(
        query_features_qe=residual_feats_qe,
        sample_similarity=sim_ss_global,
        local_similarity=local_sim_ss,
        graph_min_confidence=float(args.graph_min_confidence),
        base_alpha_ss=float(args.rerank_alpha_ss),
        reciprocal_topk=max(5, int(args.residual_mutual_topk) if int(args.residual_mutual_topk) > 0 else 10),
        feature_normalization=str(getattr(args, 'edge_feature_normalization', 'robust_quantile')),
        weight_global_strength=float(getattr(args, 'edge_weight_global_strength', 0.35)),
        weight_global_margin=float(getattr(args, 'edge_weight_global_margin', 0.25)),
        weight_reciprocal=float(getattr(args, 'edge_weight_reciprocal', 0.20)),
        weight_local=float(getattr(args, 'edge_weight_local', 0.20)),
        local_gate_threshold=float(getattr(args, 'local_gate_threshold', 0.50)),
        recip_only_threshold_bonus=float(getattr(args, 'recip_only_threshold_bonus', 0.06)),
        recip_no_local_threshold_bonus=float(getattr(args, 'recip_no_local_threshold_bonus', 0.0)),
        bridge_suppression_giant_ratio=float(getattr(args, 'bridge_suppression_giant_ratio', 0.0)),
        bridge_suppression_threshold_penalty=float(getattr(args, 'bridge_suppression_threshold_penalty', 0.0)),
        bridge_suppression_overlap_max=float(getattr(args, 'bridge_suppression_overlap_max', 0.22)),
        pair_aux_evidence=pair_aux_evidence,
        learned_edge_scorer=learned_edge_scorer,
        learned_edge_scorer_blend=float(getattr(args, 'edge_scorer_blend', 0.50)),
    )
    sim_ss = fuse_similarity_with_edge_gating(edge_evidence)
    sim_ss, kept_pairs = _apply_mutual_knn_filter(
        sim_ss,
        topk=int(args.residual_mutual_topk),
        min_sim=float(args.residual_min_sim),
    )
    threshold = eps_to_similarity_threshold(float(cluster_eps))
    threshold_debug = _threshold_graph_debug(sim_ss, threshold=threshold)
    cluster_labels = (
        _cluster_from_similarity(
            sim_ss,
            threshold=threshold,
            backend=str(cluster_backend),
            hdbscan_min_cluster_size=int(args.discovery_hdbscan_min_cluster_size),
            hdbscan_min_samples=int(args.discovery_hdbscan_min_samples),
        )
        if residual_idx.size > 0
        else np.zeros((0,), dtype=int)
    )
    split_stats = {
        'large_split_count_before': int(len(np.unique(cluster_labels))),
        'large_split_count_after': int(len(np.unique(cluster_labels))),
        'large_split_applied_clusters': 0,
        'large_split_rounds': 0,
        'large_split_trigger_size': 0,
    }
    if bool(getattr(args, 'split_large_clusters', True)) and residual_idx.size > 0:
        cluster_labels, split_stats = _split_large_clusters(
            cluster_labels=np.asarray(cluster_labels, dtype=int),
            edge_evidence=edge_evidence,
            sim_ss=np.asarray(sim_ss, dtype=np.float32),
            threshold=float(threshold),
            split_ratio=float(getattr(args, 'split_large_cluster_ratio', 0.12)),
            min_cluster_size=int(getattr(args, 'split_large_cluster_min_size', 64)),
            threshold_delta=float(getattr(args, 'split_large_cluster_threshold_delta', 0.04)),
            split_backend=str(getattr(args, 'split_large_cluster_backend', 'connected_components')),
            max_rounds=int(getattr(args, 'split_large_cluster_max_rounds', 2)),
            hdbscan_min_cluster_size=int(args.discovery_hdbscan_min_cluster_size),
            hdbscan_min_samples=int(args.discovery_hdbscan_min_samples),
        )
    rescue_stats = {
        'small_cluster_rescue_count_before': int(len(np.unique(cluster_labels))),
        'small_cluster_rescue_count_after': int(len(np.unique(cluster_labels))),
        'small_cluster_rescue_candidate_count': 0,
        'small_cluster_rescue_merged': 0,
        'small_cluster_rescue_threshold': float('nan'),
        'small_cluster_rescue_target_max_size': int(getattr(args, 'small_cluster_rescue_target_max_size', 0)),
        'small_cluster_rescue_forbid_topk_largest': int(getattr(args, 'small_cluster_rescue_forbid_topk_largest', 0)),
        'small_cluster_rescue_margin': float(getattr(args, 'small_cluster_rescue_margin', 0.0)),
        'small_cluster_rescue_conf_min': float(getattr(args, 'small_cluster_rescue_conf_min', 0.0)),
        'small_cluster_rescue_min_distinct_target_members': int(getattr(args, 'small_cluster_rescue_min_distinct_target_members', 1)),
        'small_cluster_rescue_centroid_weight': float(getattr(args, 'small_cluster_rescue_centroid_weight', 0.0)),
        'small_cluster_rescue_centroid_min_sim': float(getattr(args, 'small_cluster_rescue_centroid_min_sim', 0.0)),
        'small_cluster_rescue_reject_large_target': 0,
        'small_cluster_rescue_reject_support': 0,
        'small_cluster_rescue_reject_target_members': 0,
        'small_cluster_rescue_reject_conf': 0,
        'small_cluster_rescue_reject_margin': 0,
        'small_cluster_rescue_reject_centroid': 0,
    }
    if bool(getattr(args, 'small_cluster_rescue', True)) and residual_idx.size > 0:
        cluster_labels, rescue_stats = _rescue_small_clusters(
            cluster_labels=np.asarray(cluster_labels, dtype=int),
            edge_evidence=edge_evidence,
            sample_features=residual_feats_qe,
            threshold=float(threshold),
            max_cluster_size=int(getattr(args, 'small_cluster_rescue_max_size', 1)),
            min_support_pairs=int(getattr(args, 'small_cluster_rescue_min_support_pairs', 1)),
            topk_pairs=int(getattr(args, 'small_cluster_rescue_topk_pairs', 4)),
            threshold_delta=float(getattr(args, 'small_cluster_rescue_threshold_delta', 0.02)),
            target_max_size=int(getattr(args, 'small_cluster_rescue_target_max_size', 0)),
            forbid_topk_largest=int(getattr(args, 'small_cluster_rescue_forbid_topk_largest', 0)),
            rescue_margin=float(getattr(args, 'small_cluster_rescue_margin', 0.0)),
            rescue_conf_min=float(getattr(args, 'small_cluster_rescue_conf_min', 0.0)),
            min_distinct_target_members=int(getattr(args, 'small_cluster_rescue_min_distinct_target_members', 1)),
            centroid_weight=float(getattr(args, 'small_cluster_rescue_centroid_weight', 0.0)),
            centroid_min_sim=float(getattr(args, 'small_cluster_rescue_centroid_min_sim', 0.0)),
        )
    merge_stats = {
        'micro_cluster_count_before': int(len(np.unique(cluster_labels))),
        'micro_cluster_count_after': int(len(np.unique(cluster_labels))),
        'micro_cluster_candidate_count': 0,
        'micro_cluster_merge_pairs': 0,
        'micro_cluster_merge_threshold': float('nan'),
    }
    if bool(getattr(args, 'cluster_merge_average_link', True)) and residual_idx.size > 0:
        cluster_labels, merge_stats = _merge_micro_clusters_average_link(
            cluster_labels=np.asarray(cluster_labels, dtype=int),
            edge_evidence=edge_evidence,
            threshold=threshold,
            max_cluster_size=int(getattr(args, 'cluster_merge_max_size', 24)),
            min_support_pairs=int(getattr(args, 'cluster_merge_min_support_pairs', 2)),
            topk_pairs=int(getattr(args, 'cluster_merge_topk_pairs', 6)),
            threshold_delta=float(getattr(args, 'cluster_merge_threshold_delta', 0.03)),
        )
    final_cluster_labels = np.full((len(test_ds),), -1, dtype=int)
    if np.any(attach_mask):
        final_cluster_labels[attach_mask] = attached_proto_labels[attach_mask]
    proto_rescue_stats = {
        'hybrid_proto_attached_count': int(np.sum(attach_mask)),
        'hybrid_proto_attached_ratio': float(np.mean(attach_mask)) if attach_mask.size > 0 else 0.0,
        'hybrid_proto_rescued_clusters': 0,
        'hybrid_proto_rescued_samples': 0,
    }
    if residual_idx.size > 0:
        residual_cluster_labels = np.asarray(cluster_labels, dtype=int)
        if residual_cluster_labels.size > 0:
            residual_cluster_labels = residual_cluster_labels + int(proto_namespace_offset)
        if proto_sim_all.shape[1] > 0 and residual_cluster_labels.size > 0:
            residual_cluster_labels, proto_small_rescue_stats = _prototype_rescue_small_clusters(
                residual_cluster_labels,
                proto_sim_all[residual_idx],
                proto_labels_np,
                max_cluster_size=int(getattr(args, 'hybrid_prototype_rescue_max_size', 3)),
                rescue_threshold=float(getattr(args, 'hybrid_prototype_rescue_threshold', 0.72)),
                rescue_margin=float(getattr(args, 'hybrid_prototype_rescue_margin', 0.10)),
            )
            proto_rescue_stats.update(proto_small_rescue_stats)
        non_proto_mask = residual_cluster_labels >= 0
        next_cluster_id = int(proto_namespace_offset)
        remap: Dict[int, int] = {}
        for old_label in sorted(set(int(x) for x in residual_cluster_labels.tolist() if int(x) >= int(proto_namespace_offset))):
            remap[int(old_label)] = int(next_cluster_id)
            next_cluster_id += 1
        remapped_residual = residual_cluster_labels.copy()
        for old_label, new_label in remap.items():
            remapped_residual[residual_cluster_labels == int(old_label)] = int(new_label)
        final_cluster_labels[residual_idx] = remapped_residual
    unresolved_mask = final_cluster_labels < 0
    if np.any(unresolved_mask):
        start_id = int(np.max(final_cluster_labels[~unresolved_mask])) + 1 if np.any(~unresolved_mask) else 0
        final_cluster_labels[unresolved_mask] = np.arange(start_id, start_id + int(np.sum(unresolved_mask)), dtype=int)
    cluster_summary = _compute_cluster_size_summary(np.asarray(final_cluster_labels, dtype=int))
    pred_structure = _compute_ari_structure_diagnostics(np.asarray(final_cluster_labels), np.asarray(final_cluster_labels))
    sim_no_diag = np.asarray(sim_ss, dtype=np.float32).copy()
    np.fill_diagonal(sim_no_diag, -1.0)
    sim_top1 = np.max(sim_no_diag, axis=1) if sim_no_diag.size > 0 else np.zeros((0,), dtype=np.float32)
    print(
        f'  Discovery inference: samples={len(test_ds)} '
        f'| clusters={len(np.unique(final_cluster_labels))} '
        f'| backend={_display_cluster_backend_name(cluster_backend)} '
        f'| eps={float(cluster_eps):.3f} '
        f'| qe_k={int(qe_k)} '
        f'| proto_attach={int(proto_rescue_stats["hybrid_proto_attached_count"])} '
        f'| kept_pairs={int(kept_pairs)} '
        f'| singleton_ratio={pred_structure["singleton_ratio"]:.4f} '
        f'| singleton_cluster_ratio={pred_structure["singleton_cluster_ratio"]:.4f} '
        f'| cluster_size_p10/p50/p90={float(cluster_summary["cluster_size_p10"]):.1f}/{float(cluster_summary["cluster_size_p50"]):.1f}/{float(cluster_summary["cluster_size_p90"]):.1f} '
        f'| largest_cluster_ratio={float(cluster_summary["largest_cluster_ratio"]):.4f} '
        f'| sim_top1_p10/p50/p90={_safe_percentile(sim_top1, 10):.4f}/{_safe_percentile(sim_top1, 50):.4f}/{_safe_percentile(sim_top1, 90):.4f} '
        f'| largest_clusters_topk={cluster_summary["largest_clusters_topk"] or "none"}'
    )
    _write_v4_log(
        args,
        dataset_name,
        (
            f'TestInference samples={len(test_ds)}, clusters={len(np.unique(final_cluster_labels))}, backend={_display_cluster_backend_name(cluster_backend)}, '
            f'eps={float(cluster_eps):.3f}, qe_k={int(qe_k)}, kept_pairs={int(kept_pairs)}, '
            f'proto_attach={int(proto_rescue_stats["hybrid_proto_attached_count"])}, '
            f'proto_rescue={int(proto_rescue_stats["hybrid_proto_rescued_clusters"])}/{int(proto_rescue_stats["hybrid_proto_rescued_samples"])}, '
            f'singleton={pred_structure["singleton_ratio"]:.4f}, singleton_cluster={pred_structure["singleton_cluster_ratio"]:.4f}, '
            f'cluster_size_p10/p50/p90={float(cluster_summary["cluster_size_p10"]):.1f}/{float(cluster_summary["cluster_size_p50"]):.1f}/{float(cluster_summary["cluster_size_p90"]):.1f}, '
            f'largest_ratio={float(cluster_summary["largest_cluster_ratio"]):.4f}, '
            f'sim_top1_p10/p50/p90={_safe_percentile(sim_top1, 10):.4f}/{_safe_percentile(sim_top1, 50):.4f}/{_safe_percentile(sim_top1, 90):.4f}, '
            f'largest_clusters_topk={cluster_summary["largest_clusters_topk"] or "none"}'
        ),
    )
    if (
        not np.isnan(float(cluster_summary['largest_cluster_ratio']))
        and float(cluster_summary['largest_cluster_ratio']) > float(args.discovery_warn_largest_cluster_ratio)
    ):
        warning_line = (
            f'  Discovery warning: largest cluster ratio {float(cluster_summary["largest_cluster_ratio"]):.4f} '
            f'exceeds warning threshold {float(args.discovery_warn_largest_cluster_ratio):.4f}; '
            f'this run is at risk of over-merge.'
        )
        print(warning_line)
        _write_v4_log(args, dataset_name, warning_line.strip())
    if ss_stats is not None:
        rerank_line = (
            f'  Discovery rerank: ss_pairs={ss_stats.sample_sample_pairs} '
            f'avg_local_calls={ss_stats.avg_local_calls_per_sample:.2f}'
        )
        print(rerank_line)
    if bool(getattr(args, 'hybrid_prototype_route', False)) and prototype_memory is not None:
        print(
            f'  Hybrid prototype route: attached={int(proto_rescue_stats["hybrid_proto_attached_count"])} '
            f'({float(proto_rescue_stats["hybrid_proto_attached_ratio"]):.4f}) '
            f'| rescued_clusters={int(proto_rescue_stats["hybrid_proto_rescued_clusters"])} '
            f'| rescued_samples={int(proto_rescue_stats["hybrid_proto_rescued_samples"])}'
        )
    edge_metrics = _edge_debug_metrics(
        edge_evidence=edge_evidence,
        ss_rerank_stats=ss_stats,
        sim_ss=sim_ss,
        threshold=threshold,
    )
    bucket_metrics = _edge_bucket_metrics(
        edge_evidence=edge_evidence,
        final_labels=np.asarray(cluster_labels, dtype=int),
        gt_labels=None,
    )
    edge_debug_record = {
        'stage': 'test_inference',
        'dataset': str(dataset_name),
        'backend': str(cluster_backend),
        'cluster_eps': float(cluster_eps),
        'qe_k': int(qe_k),
        'hybrid_proto_attached_count': int(proto_rescue_stats.get('hybrid_proto_attached_count', 0)),
        'hybrid_proto_attached_ratio': float(proto_rescue_stats.get('hybrid_proto_attached_ratio', 0.0)),
        'hybrid_proto_rescued_clusters': int(proto_rescue_stats.get('hybrid_proto_rescued_clusters', 0)),
        'hybrid_proto_rescued_samples': int(proto_rescue_stats.get('hybrid_proto_rescued_samples', 0)),
        'eval_hflip_tta_enabled': float(test_embedding_debug.get('eval_hflip_tta_enabled', 0.0)),
        'hflip_feat_cos_p50': float(test_embedding_debug.get('hflip_feat_cos_p50', float('nan'))),
        'hflip_feat_cos_p90': float(test_embedding_debug.get('hflip_feat_cos_p90', float('nan'))),
        'hflip_top1_orig_p50': float(test_embedding_debug.get('hflip_top1_orig_p50', float('nan'))),
        'hflip_top1_orig_p90': float(test_embedding_debug.get('hflip_top1_orig_p90', float('nan'))),
        'hflip_top1_fused_p50': float(test_embedding_debug.get('hflip_top1_fused_p50', float('nan'))),
        'hflip_top1_fused_p90': float(test_embedding_debug.get('hflip_top1_fused_p90', float('nan'))),
        'hflip_top1_gain_p50': float(test_embedding_debug.get('hflip_top1_gain_p50', float('nan'))),
        'hflip_top1_gain_p90': float(test_embedding_debug.get('hflip_top1_gain_p90', float('nan'))),
        'proto_top1_p50': float(proto_attach_debug.get('proto_top1_p50', float('nan'))),
        'proto_top1_p90': float(proto_attach_debug.get('proto_top1_p90', float('nan'))),
        'proto_margin_p50': float(proto_attach_debug.get('proto_margin_p50', float('nan'))),
        'proto_margin_p90': float(proto_attach_debug.get('proto_margin_p90', float('nan'))),
        'proto_reject_threshold_ratio': float(proto_attach_debug.get('proto_reject_threshold_ratio', float('nan'))),
        'proto_reject_margin_ratio': float(proto_attach_debug.get('proto_reject_margin_ratio', float('nan'))),
    }
    edge_debug_record.update(edge_metrics)
    edge_debug_record.update(bucket_metrics)
    edge_debug_record.update(split_stats)
    edge_debug_record.update(rescue_stats)
    edge_debug_record.update(merge_stats)
    _print_v4_edge_debug_summary('  V4EdgeDebug(test)', edge_debug_record)
    print(_format_v4_bucket_debug_summary('  V4BucketDebug(test)', edge_debug_record))
    _save_v4_edge_debug(args, dataset_name, edge_debug_record)
    _write_v4_log(args, dataset_name, _format_v4_edge_debug_summary('V4EdgeDebug(test)', edge_debug_record))
    _write_v4_log(args, dataset_name, _format_v4_bucket_debug_summary('V4BucketDebug(test)', edge_debug_record))
    export_dir = _export_large_test_clusters(
        args=args,
        dataset_name=dataset_name,
        metadata=test_ds.metadata,
        cluster_labels=np.asarray(final_cluster_labels, dtype=int),
    )
    if export_dir:
        print(f'  Exported large test clusters -> {export_dir}')
    if args.save_submission:
        import pandas as pd

        df = pd.DataFrame({
            'image_id': test_ds.metadata['image_id'].values,
            'cluster': [f'cluster_{dataset_name}_{int(lbl)}' for lbl in final_cluster_labels.tolist()],
        })
        fn = os.path.join(args.out_dir, f'submission_{dataset_name}_pure_discovery.csv')
        df.to_csv(fn, index=False)
        print(f'  Saved pure-discovery submission to {fn}')


def run_dataset_training(args, dataset_name: str, input_size: int, lr_defaults: Sequence[float], eps_defaults: Sequence[float]) -> None:
    device = args.device if args.device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    args.device = device
    secondary_backbone_enabled = bool(_resolve_secondary_backbone_model_name(str(getattr(args, 'secondary_backbone', 'none'))))
    if (
        str(dataset_name) == 'SalamanderID2025'
        and bool(getattr(args, 'salamander_pair_verifier', False))
        and not bool(getattr(args, 'learn_edge_scorer', False))
    ):
        args.learn_edge_scorer = True
        print('Enabling linear edge scorer because Salamander pair verifier depends on it.')
    if (
        str(dataset_name) == 'SalamanderID2025'
        and secondary_backbone_enabled
        and not bool(getattr(args, 'learn_edge_scorer', False))
    ):
        args.learn_edge_scorer = True
        print('Enabling linear edge scorer because secondary backbone fusion depends on it.')
    backbone_variant = getattr(args, 'encoder_backbone', 'auto')
    model_input_size, model_preprocess = get_encoder_config_for_name(dataset_name, backbone_variant=backbone_variant)
    runtime_input_size = int(model_input_size or input_size)
    runtime_mean = tuple(float(x) for x in model_preprocess.get('mean', (0.485, 0.456, 0.406)))
    runtime_std = tuple(float(x) for x in model_preprocess.get('std', (0.229, 0.224, 0.225)))
    stripe_parts = [int(x) for x in str(getattr(args, 'salamander_stripe_parts', '2,3,4')).split(',') if str(x).strip()]
    image_preprocess = build_record_image_preprocess(
        dataset_name,
        canonicalize_orientation=bool(getattr(args, 'canonicalize_orientation', False)),
        preserve_aspect_ratio=bool(getattr(args, 'preserve_aspect_ratio', False)),
    )
    _initialize_run_output_dir(args)
    setattr(args, '_active_dataset_name', str(dataset_name))
    hf_endpoint = configure_hf_endpoint(getattr(args, 'hf_endpoint', None))
    seed_everything(int(args.seed))
    os.makedirs(args.out_dir, exist_ok=True)
    dataset_dir = os.path.join(args.out_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    _reset_v4_logs(args, dataset_name)
    run_config = _public_args_dict(args)
    run_config.update({
        'dataset_name': str(dataset_name),
        'input_size': int(runtime_input_size),
        'requested_input_size': int(input_size),
        'encoder_preprocess_mean': list(runtime_mean),
        'encoder_preprocess_std': list(runtime_std),
        'resolved_device': str(device),
        'resolved_hf_endpoint': str(hf_endpoint),
        'run_timestamp': str(getattr(args, '_run_timestamp', '')),
        'run_out_dir': str(args.out_dir),
    })
    with open(os.path.join(args.out_dir, 'run_config.json'), 'w', encoding='utf-8') as fh:
        json.dump(run_config, fh, ensure_ascii=False, indent=2)
    _write_v4_log(args, dataset_name, f'RunDir {args.out_dir}')
    _write_v4_log(args, dataset_name, f'HyperParams {json.dumps(run_config, ensure_ascii=False, sort_keys=True)}')
    print(f'Training {dataset_name} with device {device}')
    print(f'Using Hugging Face endpoint: {hf_endpoint}')
    print(f'Run directory: {args.out_dir}')
    print(f'HyperParams: {json.dumps(run_config, ensure_ascii=False, sort_keys=True)}')

    dataset_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    identity_encoder = IdentityLabelEncoder(dataset_full.metadata['identity'])
    train_split = dataset_full.get_subset(dataset_full.df['split'] == 'train')
    full_train_ds = train_split.get_subset(train_split.df['dataset'] == dataset_name)
    train_ds = train_split.get_subset(train_split.df['dataset'] == dataset_name)
    if len(train_ds) == 0:
        print(f'No training samples for {dataset_name}; switching to pure discovery mode')
        encoder, encoder_input_size, _ = _create_encoder_bundle(
            dataset_name,
            embedding_dim=args.embedding_dim,
            device='cpu',
            gem_p=args.gem_p,
            backbone_variant=backbone_variant,
            salamander_multibranch=bool(getattr(args, 'salamander_multibranch', False)),
            salamander_aux_attention=bool(getattr(args, 'salamander_aux_attention', False)),
            salamander_aux_attention_weight=float(getattr(args, 'salamander_aux_attention_weight', 0.35)),
            salamander_stripe_parts=stripe_parts,
        )
        encoder.to(device)
        _ensure_lazy_projection(encoder, encoder_input_size, device)
        eval_transform = _build_runtime_transform(args, runtime_input_size, is_training=False, mean=runtime_mean, std=runtime_std)
        eps_values = parse_float_list(args.eps_candidates)
        if not eps_values:
            eps_values = [float(v) for v in eps_defaults]
        qe_k_candidates = [int(x) for x in str(args.qe_k_candidates).split(',') if x.strip()]
        if not qe_k_candidates:
            qe_k_candidates = [0]
        generate_test_clusters_pure_discovery(
            encoder=encoder,
            dataset_full=dataset_full,
            dataset_name=dataset_name,
            transform=eval_transform,
            args=args,
            cluster_eps=float(sorted(eps_values)[len(eps_values) // 2]),
            qe_k=int(qe_k_candidates[0]),
            cluster_backend=str(args.discovery_cluster_backend),
            image_preprocess=image_preprocess,
        )
        return
    train_ds, val_cluster_ds, val_split_info = split_train_cluster_val(
        train_ds,
        args.val_frac,
        seed=int(args.seed),
        cap_per_identity=int(getattr(args, 'val_cluster_cap_per_identity', 32)),
        min_per_identity=int(getattr(args, 'val_cluster_min_per_identity', 12)),
    )
    if val_cluster_ds is None or len(val_cluster_ds) == 0:
        print('No held-out validation cluster split available; aborting to avoid leakage.')
        return
    train_split_stats = _summarize_identity_sizes(train_ds)
    val_split_stats = _summarize_identity_sizes(val_cluster_ds)
    split_line = (
        f'ValClusterSplit train_samples={train_split_stats["sample_count"]}, train_ids={train_split_stats["identity_count"]}, '
        f'val_samples={val_split_stats["sample_count"]}, val_ids={val_split_stats["identity_count"]}, '
        f'val_size_p10/p50/p90/max={float(val_split_stats["size_p10"]):.1f}/{float(val_split_stats["size_p50"]):.1f}/'
        f'{float(val_split_stats["size_p90"]):.1f}/{int(val_split_stats["size_max"])}, '
        f'val_buckets_1/2/3_4/5_8/9p={int(val_split_stats["bucket_1"])}/{int(val_split_stats["bucket_2"])}/'
        f'{int(val_split_stats["bucket_3_4"])}/{int(val_split_stats["bucket_5_8"])}/{int(val_split_stats["bucket_9p"])}, '
        f'val_cap={int(val_split_info.get("cap_per_identity", 0))}, '
        f'val_dropped={int(val_split_info.get("dropped_heldout_samples", 0))}, '
        f'val_largest_identities={val_split_stats["largest_identities"] or "none"}, '
        f'val_identity_sizes={val_split_stats["identity_sizes"] or "none"}'
    )
    print(f'  {split_line}')
    _write_v4_log(args, dataset_name, split_line)

    lr_values = parse_float_list(args.lr_grid)
    if not lr_values:
        lr_values = [args.lr] if args.lr else list(lr_defaults)
    eps_values = parse_float_list(args.eps_candidates)
    if not eps_values:
        eps_values = [float(v) for v in eps_defaults]
    eps_values = sorted(set(float(v) for v in eps_values))
    eval_eps_triplet = select_eval_eps_triplet(eps_values)
    eval_cluster_eps = eval_eps_triplet[len(eval_eps_triplet) // 2] if eval_eps_triplet else float(eps_values[0])
    qe_k_candidates = [int(x) for x in str(args.qe_k_candidates).split(',') if x.strip()]
    if not qe_k_candidates:
        qe_k_candidates = [0]
    eval_qe_k = int(qe_k_candidates[0])
    cluster_backend_values = [x.strip() for x in str(args.discovery_cluster_backend_grid).split(',') if x.strip()]
    if not cluster_backend_values:
        cluster_backend_values = [str(args.discovery_cluster_backend)]
    reranker = LocalFeatureReranker(
        root=args.root,
        device=device,
        backend=args.rerank_backend,
        image_size=int(args.rerank_image_size),
        min_matches=int(args.rerank_min_matches),
        disable_cache=bool(args.rerank_disable_cache),
    )
    if reranker.warning:
        print(f'  Rerank info: {reranker.warning}')

    train_transform = _build_runtime_transform(args, runtime_input_size, is_training=True, mean=runtime_mean, std=runtime_std)
    eval_transform = _build_runtime_transform(args, runtime_input_size, is_training=False, mean=runtime_mean, std=runtime_std)
    train_labels_for_proto = identity_encoder.encode_series(train_ds.metadata['identity'].fillna('').astype(str).tolist())
    active_train_labels = sorted(set(int(x) for x in train_labels_for_proto.tolist() if int(x) >= 0))
    eval_records: List[Dict[str, Any]] = []
    use_scaled_backbone_lr = dataset_name in {'SalamanderID2025', 'SeaTurtleID2022'}
    backbone_unfreeze_epoch = int(args.backbone_freeze_epochs)
    use_salamander_orientation_sampling = bool(
        dataset_name == 'SalamanderID2025' and getattr(args, 'salamander_orientation_pair_sampling', False)
    )
    use_lynx_orientation_sampling = bool(
        dataset_name == 'LynxID2025' and getattr(args, 'lynx_orientation_pair_sampling', False)
    )
    use_salamander_orientation_align = bool(
        dataset_name == 'SalamanderID2025' and float(getattr(args, 'salamander_orientation_align_weight', 0.0)) > 0.0
    )
    train_group_keys = (
        train_ds.metadata['orientation'].fillna('').astype(str).tolist()
        if (use_salamander_orientation_sampling or use_lynx_orientation_sampling) and 'orientation' in train_ds.metadata.columns
        else None
    )
    train_group_sampling_mode = (
        'diverse'
        if use_salamander_orientation_sampling
        else (
            'prefer_same'
            if use_lynx_orientation_sampling and str(getattr(args, 'lynx_orientation_pair_sampling_mode', 'soft')).strip().lower() == 'hard'
            else ('prefer_same_soft' if use_lynx_orientation_sampling else 'diverse')
        )
    )

    for lr in lr_values:
        print(f'Running discovery epoch grid for lr={lr:.1e}')
        K = args.k
        P = max(1, args.batch_size // K)
        train_loader = make_train_loader(
            train_ds,
            train_transform,
            p=P,
            k=K,
            num_workers=args.num_workers,
            identity_encoder=identity_encoder,
            seed=args.seed,
            image_preprocess=image_preprocess,
            group_keys=train_group_keys,
            group_sampling_mode=train_group_sampling_mode,
            return_records=use_salamander_orientation_align,
        )
        encoder, encoder_input_size, _ = _create_encoder_bundle(
            dataset_name,
            embedding_dim=args.embedding_dim,
            device='cpu',
            gem_p=args.gem_p,
            backbone_variant=backbone_variant,
            salamander_multibranch=bool(getattr(args, 'salamander_multibranch', False)),
            salamander_aux_attention=bool(getattr(args, 'salamander_aux_attention', False)),
            salamander_aux_attention_weight=float(getattr(args, 'salamander_aux_attention_weight', 0.35)),
            salamander_stripe_parts=stripe_parts,
        )
        encoder.to(device)
        _ensure_lazy_projection(encoder, encoder_input_size, device)
        backbone_module = _extract_backbone_module(encoder)
        backbone_frozen = False
        if backbone_module is not None:
            _set_requires_grad(backbone_module, False)
            backbone_frozen = True
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, encoder.parameters()), lr=lr, weight_decay=args.weight_decay)
        scaler = torch.cuda.amp.GradScaler(enabled=('cuda' in device and torch.cuda.is_available()))
        prototype_memory = PrototypeMemory(
            active_labels=active_train_labels,
            embedding_dim=args.embedding_dim,
            momentum=args.ema_momentum,
            device=device,
        )
        for epoch in range(1, args.epochs + 1):
            encoder.train()
            total_loss = 0.0
            total_proto_nce = 0.0
            total_supcon = 0.0
            total_triplet = 0.0
            total_orientation_align = 0.0
            total_patch_consistency = 0.0
            total_orientation_pairs = 0.0
            orientation_pair_sim_sum = 0.0
            orientation_pair_sim_batches = 0
            patch_consistency_sim_sum = 0.0
            patch_consistency_batches = 0
            n_batches = 0
            for batch in train_loader:
                imgs, labels, batch_meta = _unpack_train_batch(batch)
                imgs = imgs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=('cuda' in device and torch.cuda.is_available())):
                    emb = encoder(imgs)
                    prototype_memory.update(emb.detach(), labels)
                    loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory, temperature=args.temperature)
                    loss_supcon = supervised_contrastive_loss(emb, labels, temperature=args.supcon_temperature)
                    loss_triplet = batch_hard_triplet_loss(
                        emb,
                        labels,
                        margin=float(getattr(args, 'triplet_margin', 0.2)),
                    )
                    loss_orientation_align = emb.sum() * 0.0
                    loss_patch_consistency = emb.sum() * 0.0
                    patch_consistency_stats = {'mean_cos': float('nan'), 'sample_count': 0.0}
                    if use_salamander_orientation_align:
                        orientation_codes = _batch_orientation_codes(batch_meta, device=labels.device)
                        loss_orientation_align, orientation_stats = salamander_cross_orientation_alignment_loss(
                            emb,
                            labels,
                            orientation_codes,
                            target_similarity=float(getattr(args, 'salamander_orientation_align_target', 0.75)),
                        )
                    else:
                        orientation_stats = {'pair_count': 0.0, 'pair_mean_sim': float('nan')}
                    if (
                        str(dataset_name) == 'LynxID2025'
                        and float(getattr(args, 'lynx_patch_consistency_weight', 0.0)) > 0.0
                    ):
                        aux_outputs = _get_encoder_aux_outputs(encoder)
                        if aux_outputs:
                            loss_patch_consistency, patch_consistency_stats = lynx_patch_consistency_loss(aux_outputs)
                    loss = (
                        float(args.proto_weight) * loss_proto_nce
                        + float(args.supcon_weight) * loss_supcon
                        + float(getattr(args, 'triplet_weight', 0.0)) * loss_triplet
                        + float(getattr(args, 'salamander_orientation_align_weight', 0.0)) * loss_orientation_align
                        + float(getattr(args, 'lynx_patch_consistency_weight', 0.0)) * loss_patch_consistency
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.item())
                total_proto_nce += float(loss_proto_nce.item())
                total_supcon += float(loss_supcon.item())
                total_triplet += float(loss_triplet.item())
                total_orientation_align += float(loss_orientation_align.item())
                total_patch_consistency += float(loss_patch_consistency.item())
                total_orientation_pairs += float(orientation_stats['pair_count'])
                if not np.isnan(float(orientation_stats['pair_mean_sim'])):
                    orientation_pair_sim_sum += float(orientation_stats['pair_mean_sim'])
                    orientation_pair_sim_batches += 1
                if not np.isnan(float(patch_consistency_stats['mean_cos'])):
                    patch_consistency_sim_sum += float(patch_consistency_stats['mean_cos'])
                    patch_consistency_batches += 1
                n_batches += 1
            if epoch % args.log_every == 0 or epoch == args.epochs:
                avg_loss = total_loss / max(1, n_batches)
                avg_proto_nce = total_proto_nce / max(1, n_batches)
                avg_supcon = total_supcon / max(1, n_batches)
                avg_triplet = total_triplet / max(1, n_batches)
                avg_orientation_align = total_orientation_align / max(1, n_batches)
                avg_patch_consistency = total_patch_consistency / max(1, n_batches)
                avg_orientation_pairs = total_orientation_pairs / max(1, n_batches)
                avg_orientation_pair_sim = orientation_pair_sim_sum / max(1, orientation_pair_sim_batches)
                avg_patch_pair_sim = patch_consistency_sim_sum / max(1, patch_consistency_batches)
                print(
                    f'  lr={lr:.1e} epoch {epoch}/{args.epochs} loss={avg_loss:.4f} '
                    f'ProtoNCE={avg_proto_nce:.4f} SupCon={avg_supcon:.4f} Triplet={avg_triplet:.4f} '
                    f'OrientAlign={avg_orientation_align:.4f} PatchCons={avg_patch_consistency:.4f} '
                    f'cross_orient_pairs/batch={avg_orientation_pairs:.2f} '
                    f'cross_orient_sim={avg_orientation_pair_sim:.4f} '
                    f'patch_branch_cos={avg_patch_pair_sim:.4f}'
                )
            if epoch % int(args.val_every) == 0 or epoch == args.epochs:
                print('   Starting pure-discovery validation (rough epoch check)...')
                cache = prepare_discovery_cache_from_dataset(
                    encoder=encoder,
                    wl_dataset=val_cluster_ds,
                    transform=eval_transform,
                    identity_encoder=identity_encoder,
                    image_preprocess=image_preprocess,
                    device=device,
                    eval_batch_size=args.eval_batch_size,
                    num_workers=args.num_workers,
                    seed=int(args.seed),
                    eval_hflip_tta=bool(getattr(args, 'eval_hflip_tta', False)),
                    enable_salamander_pair_verifier=bool(getattr(args, 'salamander_pair_verifier', False)),
                    salamander_pair_image_size=int(getattr(args, 'salamander_pair_image_size', 96)),
                    secondary_backbone=str(getattr(args, 'secondary_backbone', 'none')),
                    secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
                    secondary_backbone_batch_size=int(getattr(args, 'secondary_backbone_batch_size', 16)),
                    secondary_backbone_apply_preprocess=bool(getattr(args, 'secondary_backbone_apply_preprocess', False)),
                )
                if cache is not None:
                    metrics = compute_pure_discovery_val_metrics_from_cache(
                        cache=cache,
                        cluster_eps=float(eval_cluster_eps),
                        qe_k=int(eval_qe_k),
                        qe_alpha=float(args.qe_alpha),
                        reranker=reranker,
                        rerank_topk=int(args.rerank_topk),
                        rerank_alpha_ss=float(args.rerank_alpha_ss),
                        residual_mutual_topk=int(args.residual_mutual_topk),
                        residual_min_sim=float(args.residual_min_sim),
                        graph_min_confidence=float(args.graph_min_confidence),
                        cluster_backend=str(args.discovery_cluster_backend),
                        split_large_clusters=bool(args.split_large_clusters),
                        split_large_cluster_ratio=float(args.split_large_cluster_ratio),
                        split_large_cluster_min_size=int(args.split_large_cluster_min_size),
                        split_large_cluster_threshold_delta=float(args.split_large_cluster_threshold_delta),
                        split_large_cluster_max_rounds=int(args.split_large_cluster_max_rounds),
                        split_large_cluster_backend=str(args.split_large_cluster_backend),
                        small_cluster_rescue=bool(args.small_cluster_rescue),
                        small_cluster_rescue_max_size=int(args.small_cluster_rescue_max_size),
                        small_cluster_rescue_min_support_pairs=int(args.small_cluster_rescue_min_support_pairs),
                        small_cluster_rescue_topk_pairs=int(args.small_cluster_rescue_topk_pairs),
                        small_cluster_rescue_threshold_delta=float(args.small_cluster_rescue_threshold_delta),
                        small_cluster_rescue_target_max_size=int(getattr(args, 'small_cluster_rescue_target_max_size', 0)),
                        small_cluster_rescue_forbid_topk_largest=int(getattr(args, 'small_cluster_rescue_forbid_topk_largest', 0)),
                        small_cluster_rescue_margin=float(getattr(args, 'small_cluster_rescue_margin', 0.0)),
                        small_cluster_rescue_conf_min=float(getattr(args, 'small_cluster_rescue_conf_min', 0.0)),
                        small_cluster_rescue_min_distinct_target_members=int(getattr(args, 'small_cluster_rescue_min_distinct_target_members', 1)),
                        cluster_merge_average_link=bool(args.cluster_merge_average_link),
                        cluster_merge_max_size=int(args.cluster_merge_max_size),
                        cluster_merge_min_support_pairs=int(args.cluster_merge_min_support_pairs),
                        cluster_merge_topk_pairs=int(args.cluster_merge_topk_pairs),
                        cluster_merge_threshold_delta=float(args.cluster_merge_threshold_delta),
                        hdbscan_min_cluster_size=int(args.discovery_hdbscan_min_cluster_size),
                        hdbscan_min_samples=int(args.discovery_hdbscan_min_samples),
                        edge_feature_normalization=str(args.edge_feature_normalization),
                        edge_weight_global_strength=float(args.edge_weight_global_strength),
                        edge_weight_global_margin=float(args.edge_weight_global_margin),
                        edge_weight_reciprocal=float(args.edge_weight_reciprocal),
                        edge_weight_local=float(args.edge_weight_local),
                        local_gate_threshold=float(getattr(args, 'local_gate_threshold', 0.50)),
                        recip_only_threshold_bonus=float(args.recip_only_threshold_bonus),
                        recip_no_local_threshold_bonus=float(getattr(args, 'recip_no_local_threshold_bonus', 0.0)),
                        bridge_suppression_giant_ratio=float(getattr(args, 'bridge_suppression_giant_ratio', 0.0)),
                        bridge_suppression_threshold_penalty=float(getattr(args, 'bridge_suppression_threshold_penalty', 0.0)),
                        bridge_suppression_overlap_max=float(getattr(args, 'bridge_suppression_overlap_max', 0.22)),
                        learn_edge_scorer=bool(args.learn_edge_scorer),
                        edge_scorer_max_pairs=int(args.edge_scorer_max_pairs),
                        edge_scorer_min_positive_pairs=int(args.edge_scorer_min_positive_pairs),
                        edge_scorer_blend=float(args.edge_scorer_blend),
                        salamander_pair_topk=int(getattr(args, 'salamander_pair_topk', 12)),
                        secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
                        embedding_postprocess=str(getattr(args, 'embedding_postprocess', 'none')),
                        embedding_postprocess_dim=int(getattr(args, 'embedding_postprocess_dim', 0)),
                        embedding_postprocess_reg=float(getattr(args, 'embedding_postprocess_reg', 1e-4)),
                        embedding_fusion_mode=str(getattr(args, 'embedding_fusion_mode', 'none')),
                        embedding_fusion_weight=float(getattr(args, 'embedding_fusion_weight', 0.5)),
                    )
                    print(
                        f'   Discovery rough ARI_all: {metrics["ari_all"]:.4f} '
                        f'| cluster_ari: {metrics["ari_residual"]:.4f} '
                        f'| split_rate: {metrics["split_rate"]:.4f} '
                        f'| merge_rate: {metrics["merge_rate"]:.4f} '
                        f'| singleton_ratio: {metrics["singleton_ratio"]:.4f} '
                        f'| singleton_cluster_ratio: {metrics["singleton_cluster_ratio"]:.4f} '
                        f'| clusters: {metrics["cluster_count"]} '
                        f'| largest_ratio: {metrics["largest_cluster_ratio"]:.4f} '
                        f'| cluster_size_p10/p50/p90: {metrics["cluster_size_p10"]:.1f}/{metrics["cluster_size_p50"]:.1f}/{metrics["cluster_size_p90"]:.1f} '
                        f'| sim_top1_p10/p50/p90: {metrics["sim_top1_p10"]:.4f}/{metrics["sim_top1_p50"]:.4f}/{metrics["sim_top1_p90"]:.4f} '
                        f'| eval_backend: {_display_cluster_backend_name(metrics["cluster_backend"])} '
                        f'| eval_eps: {eval_cluster_eps:.3f} '
                        f'| eval_qe_k: {eval_qe_k} '
                        f'| Epoch {epoch}'
                    )
                    print(
                        f'   DiscoveryDebug kept_pairs={metrics["kept_residual_pairs"]} '
                        f'| ss_pairs={metrics["sample_sample_pairs"]} '
                        f'| avg_local_calls={metrics["avg_local_calls_residual"]:.2f} '
                        f'| largest_clusters_topk={metrics["largest_clusters_topk"] or "none"}'
                    )
                    edge_debug_record = {
                        'stage': 'val_epoch',
                        'dataset': str(dataset_name),
                        'lr': float(lr),
                        'epoch': int(epoch),
                        'cluster_eps': float(eval_cluster_eps),
                        'qe_k': int(eval_qe_k),
                        'backend': str(args.discovery_cluster_backend),
                        'edge_keep_ratio': float(metrics.get('edge_keep_ratio', float('nan'))),
                        'high_confidence_edge_ratio': float(metrics.get('high_confidence_edge_ratio', float('nan'))),
                        'mean_adaptive_alpha_ss': float(metrics.get('mean_adaptive_alpha_ss', float('nan'))),
                        'local_supported_edge_ratio': float(metrics.get('local_supported_edge_ratio', float('nan'))),
                        'local_nonzero_ratio': float(metrics.get('local_nonzero_ratio', float('nan'))),
                        'local_evaluated_ratio': float(metrics.get('local_evaluated_ratio', float('nan'))),
                        'local_positive_ratio_all': float(metrics.get('local_positive_ratio_all', float('nan'))),
                        'local_positive_ratio_eval': float(metrics.get('local_positive_ratio_eval', float('nan'))),
                        'local_raw_p50': float(metrics.get('local_raw_p50', float('nan'))),
                        'local_raw_p90': float(metrics.get('local_raw_p90', float('nan'))),
                        'local_raw_max': float(metrics.get('local_raw_max', float('nan'))),
                        'local_raw_gt_050_ratio': float(metrics.get('local_raw_gt_050_ratio', float('nan'))),
                        'local_raw_gt_055_ratio': float(metrics.get('local_raw_gt_055_ratio', float('nan'))),
                        'local_raw_gt_060_ratio': float(metrics.get('local_raw_gt_060_ratio', float('nan'))),
                        'margin_gate_ratio': float(metrics.get('margin_gate_ratio', float('nan'))),
                        'strong_margin_gate_ratio': float(metrics.get('strong_margin_gate_ratio', float('nan'))),
                        'strength_gate_ratio': float(metrics.get('strength_gate_ratio', float('nan'))),
                        'reciprocal_margin_gate_ratio': float(metrics.get('reciprocal_margin_gate_ratio', float('nan'))),
                        'reciprocal_overlap_gate_ratio': float(metrics.get('reciprocal_overlap_gate_ratio', float('nan'))),
                        'reciprocal_core_gate_ratio': float(metrics.get('reciprocal_core_gate_ratio', float('nan'))),
                        'safe_degree_pair_ratio': float(metrics.get('safe_degree_pair_ratio', float('nan'))),
                        'high_degree_node_ratio': float(metrics.get('high_degree_node_ratio', float('nan'))),
                        'high_degree_threshold': float(metrics.get('high_degree_threshold', float('nan'))),
                        'reciprocal_gate_ratio': float(metrics.get('reciprocal_gate_ratio', float('nan'))),
                        'local_gate_ratio': float(metrics.get('local_gate_ratio', float('nan'))),
                        'overlap_gate_ratio': float(metrics.get('overlap_gate_ratio', float('nan'))),
                        'global_only_gate_ratio': float(metrics.get('global_only_gate_ratio', float('nan'))),
                        'reciprocal_nonzero_ratio': float(metrics.get('reciprocal_nonzero_ratio', float('nan'))),
                        'reciprocal_pair_count': float(metrics.get('reciprocal_pair_count', float('nan'))),
                        'kept_reciprocal_ratio': float(metrics.get('kept_reciprocal_ratio', float('nan'))),
                        'kept_local_ratio': float(metrics.get('kept_local_ratio', float('nan'))),
                        'kept_global_only_ratio': float(metrics.get('kept_global_only_ratio', float('nan'))),
                        'kept_overlap_ratio': float(metrics.get('kept_overlap_ratio', float('nan'))),
                        'kept_multi_evidence_ratio': float(metrics.get('kept_multi_evidence_ratio', float('nan'))),
                        'local_score_p50': float(metrics.get('local_score_p50', float('nan'))),
                        'local_score_p90': float(metrics.get('local_score_p90', float('nan'))),
                        'local_score_max': float(metrics.get('local_score_max', float('nan'))),
                        'kept_degree_p50': float(metrics.get('kept_degree_p50', float('nan'))),
                        'kept_degree_p90': float(metrics.get('kept_degree_p90', float('nan'))),
                        'prekeep_degree_p50': float(metrics.get('prekeep_degree_p50', float('nan'))),
                        'prekeep_degree_p90': float(metrics.get('prekeep_degree_p90', float('nan'))),
                        'kept_high_degree_pair_ratio': float(metrics.get('kept_high_degree_pair_ratio', float('nan'))),
                        'isolated_keep_ratio': float(metrics.get('isolated_keep_ratio', float('nan'))),
                        'neighbor_overlap_p50': float(metrics.get('neighbor_overlap_p50', float('nan'))),
                        'neighbor_overlap_p90': float(metrics.get('neighbor_overlap_p90', float('nan'))),
                        'threshold_edge_ratio': float(metrics.get('threshold_edge_ratio', float('nan'))),
                        'threshold_degree_p50': float(metrics.get('threshold_degree_p50', float('nan'))),
                        'threshold_degree_p90': float(metrics.get('threshold_degree_p90', float('nan'))),
                        'threshold_isolated_ratio': float(metrics.get('threshold_isolated_ratio', float('nan'))),
                        'threshold_component_count': float(metrics.get('threshold_component_count', float('nan'))),
                        'giant_component_ratio': float(metrics.get('giant_component_ratio', float('nan'))),
                        'giant_keep_edge_ratio': float(metrics.get('giant_keep_edge_ratio', float('nan'))),
                        'giant_global_only_ratio': float(metrics.get('giant_global_only_ratio', float('nan'))),
                        'giant_local_ratio': float(metrics.get('giant_local_ratio', float('nan'))),
                        'giant_reciprocal_ratio': float(metrics.get('giant_reciprocal_ratio', float('nan'))),
                        'giant_multi_evidence_ratio': float(metrics.get('giant_multi_evidence_ratio', float('nan'))),
                        'boundary_keep_edge_ratio': float(metrics.get('boundary_keep_edge_ratio', float('nan'))),
                        'boundary_global_only_ratio': float(metrics.get('boundary_global_only_ratio', float('nan'))),
                        'boundary_local_ratio': float(metrics.get('boundary_local_ratio', float('nan'))),
                        'boundary_reciprocal_ratio': float(metrics.get('boundary_reciprocal_ratio', float('nan'))),
                        'boundary_recip_no_local_ratio': float(metrics.get('boundary_recip_no_local_ratio', float('nan'))),
                        'boundary_multi_evidence_ratio': float(metrics.get('boundary_multi_evidence_ratio', float('nan'))),
                        'bucket_reciprocal_only_ratio': float(metrics.get('bucket_reciprocal_only_ratio', float('nan'))),
                        'bucket_reciprocal_no_local_ratio': float(metrics.get('bucket_reciprocal_no_local_ratio', float('nan'))),
                        'bucket_reciprocal_local_ratio': float(metrics.get('bucket_reciprocal_local_ratio', float('nan'))),
                        'bucket_local_only_ratio': float(metrics.get('bucket_local_only_ratio', float('nan'))),
                        'bucket_global_only_ratio': float(metrics.get('bucket_global_only_ratio', float('nan'))),
                        'bucket_high_degree_ratio': float(metrics.get('bucket_high_degree_ratio', float('nan'))),
                        'bucket_boundary_ratio': float(metrics.get('bucket_boundary_ratio', float('nan'))),
                        'role_giant_interior_ratio': float(metrics.get('role_giant_interior_ratio', float('nan'))),
                        'role_giant_boundary_ratio': float(metrics.get('role_giant_boundary_ratio', float('nan'))),
                        'role_non_giant_interior_ratio': float(metrics.get('role_non_giant_interior_ratio', float('nan'))),
                        'giant_confidence_p50': float(metrics.get('giant_confidence_p50', float('nan'))),
                        'giant_confidence_p90': float(metrics.get('giant_confidence_p90', float('nan'))),
                        'boundary_confidence_p50': float(metrics.get('boundary_confidence_p50', float('nan'))),
                        'boundary_confidence_p90': float(metrics.get('boundary_confidence_p90', float('nan'))),
                        'val_edge_precision_all': float(metrics.get('val_edge_precision_all', float('nan'))),
                        'val_edge_precision_reciprocal_only': float(metrics.get('val_edge_precision_reciprocal_only', float('nan'))),
                        'val_edge_precision_reciprocal_no_local': float(metrics.get('val_edge_precision_reciprocal_no_local', float('nan'))),
                        'val_edge_precision_reciprocal_local': float(metrics.get('val_edge_precision_reciprocal_local', float('nan'))),
                        'val_edge_precision_local_only': float(metrics.get('val_edge_precision_local_only', float('nan'))),
                        'val_edge_precision_global_only': float(metrics.get('val_edge_precision_global_only', float('nan'))),
                        'val_edge_precision_high_degree': float(metrics.get('val_edge_precision_high_degree', float('nan'))),
                        'val_edge_precision_boundary': float(metrics.get('val_edge_precision_boundary', float('nan'))),
                        'global_margin_p50': float(metrics.get('global_margin_p50', float('nan'))),
                        'global_margin_p90': float(metrics.get('global_margin_p90', float('nan'))),
                        'reciprocal_support_p50': float(metrics.get('reciprocal_support_p50', float('nan'))),
                        'reciprocal_support_p90': float(metrics.get('reciprocal_support_p90', float('nan'))),
                        'large_split_count_before': int(metrics.get('large_split_count_before', 0)),
                        'large_split_count_after': int(metrics.get('large_split_count_after', 0)),
                        'large_split_applied_clusters': int(metrics.get('large_split_applied_clusters', 0)),
                        'large_split_rounds': int(metrics.get('large_split_rounds', 0)),
                        'large_split_trigger_size': int(metrics.get('large_split_trigger_size', 0)),
                        'large_split_backend': str(metrics.get('large_split_backend', '')),
                        'small_cluster_rescue_count_before': int(metrics.get('small_cluster_rescue_count_before', 0)),
                        'small_cluster_rescue_count_after': int(metrics.get('small_cluster_rescue_count_after', 0)),
                        'small_cluster_rescue_candidate_count': int(metrics.get('small_cluster_rescue_candidate_count', 0)),
                        'small_cluster_rescue_merged': int(metrics.get('small_cluster_rescue_merged', 0)),
                        'small_cluster_rescue_threshold': float(metrics.get('small_cluster_rescue_threshold', float('nan'))),
                        'small_cluster_rescue_target_max_size': int(metrics.get('small_cluster_rescue_target_max_size', 0)),
                        'small_cluster_rescue_forbid_topk_largest': int(metrics.get('small_cluster_rescue_forbid_topk_largest', 0)),
                        'small_cluster_rescue_margin': float(metrics.get('small_cluster_rescue_margin', float('nan'))),
                        'small_cluster_rescue_conf_min': float(metrics.get('small_cluster_rescue_conf_min', float('nan'))),
                        'small_cluster_rescue_min_distinct_target_members': int(metrics.get('small_cluster_rescue_min_distinct_target_members', 0)),
                        'small_cluster_rescue_reject_large_target': int(metrics.get('small_cluster_rescue_reject_large_target', 0)),
                        'small_cluster_rescue_reject_support': int(metrics.get('small_cluster_rescue_reject_support', 0)),
                        'small_cluster_rescue_reject_target_members': int(metrics.get('small_cluster_rescue_reject_target_members', 0)),
                        'small_cluster_rescue_reject_conf': int(metrics.get('small_cluster_rescue_reject_conf', 0)),
                        'small_cluster_rescue_reject_margin': int(metrics.get('small_cluster_rescue_reject_margin', 0)),
                        'micro_cluster_count_before': int(metrics.get('micro_cluster_count_before', 0)),
                        'micro_cluster_count_after': int(metrics.get('micro_cluster_count_after', 0)),
                        'micro_cluster_candidate_count': int(metrics.get('micro_cluster_candidate_count', 0)),
                        'micro_cluster_merge_pairs': int(metrics.get('micro_cluster_merge_pairs', 0)),
                        'learned_edge_scorer_enabled': float(metrics.get('learned_edge_scorer_enabled', 0.0)),
                        'learned_edge_scorer_blend': float(metrics.get('learned_edge_scorer_blend', float('nan'))),
                        'learned_edge_scorer_train_pairs': float(metrics.get('learned_edge_scorer_train_pairs', 0.0)),
                        'learned_edge_scorer_train_positive_rate': float(metrics.get('learned_edge_scorer_train_positive_rate', float('nan'))),
                        'eval_hflip_tta_enabled': float(metrics.get('eval_hflip_tta_enabled', 0.0)),
                        'hflip_feat_cos_p50': float(metrics.get('hflip_feat_cos_p50', float('nan'))),
                        'hflip_feat_cos_p90': float(metrics.get('hflip_feat_cos_p90', float('nan'))),
                        'hflip_top1_orig_p50': float(metrics.get('hflip_top1_orig_p50', float('nan'))),
                        'hflip_top1_orig_p90': float(metrics.get('hflip_top1_orig_p90', float('nan'))),
                        'hflip_top1_fused_p50': float(metrics.get('hflip_top1_fused_p50', float('nan'))),
                        'hflip_top1_fused_p90': float(metrics.get('hflip_top1_fused_p90', float('nan'))),
                        'hflip_top1_gain_p50': float(metrics.get('hflip_top1_gain_p50', float('nan'))),
                        'hflip_top1_gain_p90': float(metrics.get('hflip_top1_gain_p90', float('nan'))),
                    }
                    if bool(getattr(args, 'log_val_edge_detail', False)):
                        _print_v4_edge_debug_summary('   V4EdgeDebug(val)', edge_debug_record)
                        print(_format_v4_bucket_debug_summary('   V4BucketDebug(val)', edge_debug_record))
                        print(_format_v4_val_precision_summary('   V4ValPrecision(val)', edge_debug_record))
                        _save_v4_edge_debug(args, dataset_name, edge_debug_record)
                        _write_v4_log(args, dataset_name, _format_v4_edge_debug_summary('V4EdgeDebug(val)', edge_debug_record))
                        _write_v4_log(args, dataset_name, _format_v4_bucket_debug_summary('V4BucketDebug(val)', edge_debug_record))
                        _write_v4_log(args, dataset_name, _format_v4_val_precision_summary('V4ValPrecision(val)', edge_debug_record))
                    eval_records.append(
                        {
                            'lr': lr,
                            'epoch': epoch,
                            'ari_all': float(metrics['ari_all']),
                            'ari_residual': float(metrics['ari_residual']),
                            'largest_cluster_ratio': float(metrics['largest_cluster_ratio']),
                            'giant_component_ratio': float(metrics.get('giant_component_ratio', float('nan'))),
                            'state': {k: v.cpu().clone() for k, v in encoder.state_dict().items()},
                            'proto_state': prototype_memory.state_dict(),
                        }
                    )
            if backbone_frozen and epoch == backbone_unfreeze_epoch:
                backbone_lr = 0.2 * lr if use_scaled_backbone_lr else lr
                unfreeze_names = _add_backbone_unfreeze_param_group(
                    optimizer,
                    backbone=backbone_module,
                    mode=str(getattr(args, 'backbone_unfreeze_mode', 'full_backbone')),
                    lr=backbone_lr,
                    weight_decay=float(args.weight_decay),
                )
                prefix = '  ' if use_scaled_backbone_lr else '  (default) '
                print(
                    f'{prefix}Unfroze backbone after {backbone_unfreeze_epoch} epochs '
                    f'(mode={str(getattr(args, "backbone_unfreeze_mode", "full_backbone"))}, '
                    f'modules={",".join(unfreeze_names) if unfreeze_names else "none"}, '
                    f'backbone_lr={backbone_lr:.1e})'
                )
                backbone_frozen = False
        encoder.cpu()
        del encoder
        del optimizer
        del prototype_memory
        del scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not eval_records:
        print(f'No evaluation records found for {dataset_name}; skipping')
        return
    eval_records.sort(key=lambda x: _discovery_selection_key(x, args), reverse=True)
    rough_best = eval_records[0]
    print(
        f'  Discovery rough-best -> LR: {float(rough_best["lr"]):.1e}, Epoch: {int(rough_best["epoch"])}, '
        f'ARI_all: {float(rough_best["ari_all"]):.4f}, residual_ari: {float(rough_best["ari_residual"]):.4f}, '
        f'largest_ratio: {float(rough_best["largest_cluster_ratio"]):.4f}, '
        f'giant_component_ratio: {float(rough_best.get("giant_component_ratio", float("nan"))):.4f}'
    )

    rerank_top_n = min(len(eval_records), max(1, int(getattr(args, 'checkpoint_rerank_top_n', 3))))
    print(f'  Running aligned discovery tune on top-{rerank_top_n} split checkpoints...')
    reranked_records: List[Dict[str, Any]] = []
    for rank, candidate in enumerate(eval_records[:rerank_top_n], start=1):
        candidate_encoder, candidate_input_size, _ = _create_encoder_bundle(
            dataset_name,
            embedding_dim=args.embedding_dim,
            device='cpu',
            gem_p=args.gem_p,
            backbone_variant=backbone_variant,
            salamander_multibranch=bool(getattr(args, 'salamander_multibranch', False)),
            salamander_aux_attention=bool(getattr(args, 'salamander_aux_attention', False)),
            salamander_aux_attention_weight=float(getattr(args, 'salamander_aux_attention_weight', 0.35)),
            salamander_stripe_parts=stripe_parts,
        )
        candidate_encoder.to(device)
        _ensure_lazy_projection(candidate_encoder, candidate_input_size, device)
        candidate_encoder.load_state_dict(candidate['state'])
        candidate_encoder.eval()
        candidate_cache = prepare_discovery_cache_from_dataset(
            encoder=candidate_encoder,
            wl_dataset=val_cluster_ds,
            transform=eval_transform,
            identity_encoder=identity_encoder,
            image_preprocess=image_preprocess,
            device=device,
            eval_batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            seed=int(args.seed),
            eval_hflip_tta=bool(getattr(args, 'eval_hflip_tta', False)),
            enable_salamander_pair_verifier=bool(getattr(args, 'salamander_pair_verifier', False)),
            salamander_pair_image_size=int(getattr(args, 'salamander_pair_image_size', 96)),
            secondary_backbone=str(getattr(args, 'secondary_backbone', 'none')),
            secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
            secondary_backbone_batch_size=int(getattr(args, 'secondary_backbone_batch_size', 16)),
            secondary_backbone_apply_preprocess=bool(getattr(args, 'secondary_backbone_apply_preprocess', False)),
        )
        if candidate_cache is None:
            candidate_encoder.cpu()
            del candidate_encoder
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        tuned_params, tuned_metrics = tune_discovery_params_from_validation(
            cache=candidate_cache,
            reranker=reranker,
            eps_values=eps_values,
            k_candidates=qe_k_candidates,
            cluster_backend_values=cluster_backend_values,
            args=args,
        )
        candidate_result = dict(candidate)
        candidate_result['tuned_params'] = dict(tuned_params)
        candidate_result['tuned_metrics'] = dict(tuned_metrics)
        reranked_records.append(candidate_result)
        rerank_line = (
            f'CheckpointRerank rank={rank}/{rerank_top_n}, lr={float(candidate["lr"]):.1e}, epoch={int(candidate["epoch"])}, '
            f'backend={_display_cluster_backend_name(tuned_params["cluster_backend"])}, qe_k={int(tuned_params["qe_k"])}, eps={float(tuned_params["cluster_eps"]):.3f}, '
            f'ARI_all={float(tuned_metrics["ari_all"]):.4f}, cluster_ari={float(tuned_metrics["ari_residual"]):.4f}, '
            f'singleton={float(tuned_metrics["singleton_ratio"]):.4f}, singleton_cluster={float(tuned_metrics["singleton_cluster_ratio"]):.4f}, '
            f'largest_ratio={float(tuned_metrics["largest_cluster_ratio"]):.4f}, giant_component_ratio={float(tuned_metrics.get("giant_component_ratio", float("nan"))):.4f}'
        )
        print(f'  {rerank_line}')
        _write_v4_log(args, dataset_name, rerank_line)
        candidate_encoder.cpu()
        del candidate_encoder
        del candidate_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not reranked_records:
        print(f'No aligned checkpoint candidates found for {dataset_name}; skipping')
        return

    reranked_records.sort(key=lambda x: _discovery_selection_key(x['tuned_metrics'], args), reverse=True)
    best_record = reranked_records[0]
    best_lr = float(best_record['lr'])
    best_epoch = int(best_record['epoch'])
    discovery_params: Dict[str, Any] = dict(best_record['tuned_params'])
    tuned_metrics = dict(best_record['tuned_metrics'])
    print(
        f'  Discovery selected checkpoint -> LR: {best_lr:.1e}, Epoch: {best_epoch}, '
        f'backend={_display_cluster_backend_name(discovery_params["cluster_backend"])}, '
        f'qe_k={int(discovery_params["qe_k"])}, eps={float(discovery_params["cluster_eps"]):.3f}, '
        f'ARI_all={tuned_metrics["ari_all"]:.4f}, residual_ari={tuned_metrics["ari_residual"]:.4f}, '
        f'largest_ratio={tuned_metrics["largest_cluster_ratio"]:.4f}, '
        f'giant_component_ratio={tuned_metrics.get("giant_component_ratio", float("nan")):.4f}'
    )
    _write_v4_log(
        args,
        dataset_name,
        (
            f'BestCheckpoint lr={best_lr:.1e}, epoch={best_epoch}, '
            f'ARI_all={tuned_metrics["ari_all"]:.4f}, residual_ari={tuned_metrics["ari_residual"]:.4f}, '
            f'largest_ratio={tuned_metrics["largest_cluster_ratio"]:.4f}, '
            f'giant_component_ratio={tuned_metrics.get("giant_component_ratio", float("nan")):.4f}, '
            f'backend={_display_cluster_backend_name(discovery_params["cluster_backend"])}, '
            f'qe_k={int(discovery_params["qe_k"])}, eps={float(discovery_params["cluster_eps"]):.3f}'
        ),
    )

    split_encoder, split_input_size, _ = _create_encoder_bundle(
        dataset_name,
        embedding_dim=args.embedding_dim,
        device='cpu',
        gem_p=args.gem_p,
        backbone_variant=backbone_variant,
        salamander_multibranch=bool(getattr(args, 'salamander_multibranch', False)),
        salamander_aux_attention=bool(getattr(args, 'salamander_aux_attention', False)),
        salamander_aux_attention_weight=float(getattr(args, 'salamander_aux_attention_weight', 0.35)),
        salamander_stripe_parts=stripe_parts,
    )
    split_encoder.to(device)
    _ensure_lazy_projection(split_encoder, split_input_size, device)
    split_encoder.load_state_dict(best_record['state'])
    split_encoder.eval()
    split_prototype_memory = (
        PrototypeMemory.from_state_dict(best_record['proto_state'], device=device)
        if best_record.get('proto_state') is not None
        else None
    )
    split_model_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_discovery_bestsplit.pth')
    torch.save({k: v.cpu().clone() for k, v in split_encoder.state_dict().items()}, split_model_path)
    print(f'  Saved discovery best-split encoder -> {split_model_path}')

    split_val_cache = prepare_discovery_cache_from_dataset(
        encoder=split_encoder,
        wl_dataset=val_cluster_ds,
        transform=eval_transform,
        identity_encoder=identity_encoder,
        image_preprocess=image_preprocess,
        device=device,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        seed=int(args.seed),
        eval_hflip_tta=bool(getattr(args, 'eval_hflip_tta', False)),
        enable_salamander_pair_verifier=bool(getattr(args, 'salamander_pair_verifier', False)),
        salamander_pair_image_size=int(getattr(args, 'salamander_pair_image_size', 96)),
        secondary_backbone=str(getattr(args, 'secondary_backbone', 'none')),
        secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
        secondary_backbone_batch_size=int(getattr(args, 'secondary_backbone_batch_size', 16)),
        secondary_backbone_apply_preprocess=bool(getattr(args, 'secondary_backbone_apply_preprocess', False)),
    )
    learned_edge_scorer: Optional[Dict[str, Any]] = None
    if split_val_cache is not None:
        print(
            f'  FinalValTune -> backend={_display_cluster_backend_name(discovery_params["cluster_backend"])}, '
            f'qe_k={int(discovery_params["qe_k"])}, eps={float(discovery_params["cluster_eps"]):.3f}, '
            f'ARI_all={tuned_metrics["ari_all"]:.4f}, cluster_ari={tuned_metrics["ari_residual"]:.4f}, '
            f'split_rate={tuned_metrics["split_rate"]:.4f}, merge_rate={tuned_metrics["merge_rate"]:.4f}, '
            f'singleton_ratio={tuned_metrics["singleton_ratio"]:.4f}, singleton_cluster_ratio={tuned_metrics["singleton_cluster_ratio"]:.4f}, '
            f'clusters={tuned_metrics["cluster_count"]}, largest_ratio={tuned_metrics["largest_cluster_ratio"]:.4f}'
        )
        _write_v4_log(
            args,
            dataset_name,
            (
                f'FinalValTune backend={_display_cluster_backend_name(discovery_params["cluster_backend"])}, '
                f'qe_k={int(discovery_params["qe_k"])}, eps={float(discovery_params["cluster_eps"]):.3f}, '
                f'ARI_all={tuned_metrics["ari_all"]:.4f}, cluster_ari={tuned_metrics["ari_residual"]:.4f}, '
                f'split={tuned_metrics["split_rate"]:.4f}, merge={tuned_metrics["merge_rate"]:.4f}, '
                f'singleton={tuned_metrics["singleton_ratio"]:.4f}, singleton_cluster={tuned_metrics["singleton_cluster_ratio"]:.4f}, '
                f'clusters={tuned_metrics["cluster_count"]}, largest_ratio={tuned_metrics["largest_cluster_ratio"]:.4f}, '
                f'giant_component_ratio={tuned_metrics.get("giant_component_ratio", float("nan")):.4f}'
            ),
        )
        if bool(getattr(args, 'learn_edge_scorer', False)):
            learned_edge_scorer = fit_linear_edge_scorer_from_cache(
                cache=split_val_cache,
                qe_k=int(discovery_params['qe_k']),
                qe_alpha=float(args.qe_alpha),
                reranker=reranker,
                rerank_topk=int(args.rerank_topk),
                rerank_alpha_ss=float(args.rerank_alpha_ss),
                residual_mutual_topk=int(args.residual_mutual_topk),
                graph_min_confidence=float(args.graph_min_confidence),
                edge_feature_normalization=str(args.edge_feature_normalization),
                edge_weight_global_strength=float(args.edge_weight_global_strength),
                edge_weight_global_margin=float(args.edge_weight_global_margin),
                edge_weight_reciprocal=float(args.edge_weight_reciprocal),
                edge_weight_local=float(args.edge_weight_local),
                local_gate_threshold=float(getattr(args, 'local_gate_threshold', 0.50)),
                recip_only_threshold_bonus=float(args.recip_only_threshold_bonus),
                recip_no_local_threshold_bonus=float(getattr(args, 'recip_no_local_threshold_bonus', 0.0)),
                edge_scorer_max_pairs=int(args.edge_scorer_max_pairs),
                edge_scorer_min_positive_pairs=int(args.edge_scorer_min_positive_pairs),
                bridge_suppression_giant_ratio=float(getattr(args, 'bridge_suppression_giant_ratio', 0.0)),
                bridge_suppression_threshold_penalty=float(getattr(args, 'bridge_suppression_threshold_penalty', 0.0)),
                bridge_suppression_overlap_max=float(getattr(args, 'bridge_suppression_overlap_max', 0.22)),
                salamander_pair_topk=int(getattr(args, 'salamander_pair_topk', 12)),
                secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
                embedding_postprocess=str(getattr(args, 'embedding_postprocess', 'none')),
                embedding_postprocess_dim=int(getattr(args, 'embedding_postprocess_dim', 0)),
                embedding_postprocess_reg=float(getattr(args, 'embedding_postprocess_reg', 1e-4)),
                embedding_fusion_mode=str(getattr(args, 'embedding_fusion_mode', 'none')),
                embedding_fusion_weight=float(getattr(args, 'embedding_fusion_weight', 0.5)),
            )
            if learned_edge_scorer is not None:
                coef = np.asarray(learned_edge_scorer.get('coef', np.zeros((0,), dtype=np.float32)), dtype=np.float32)
                coef_txt = ','.join(f'{float(v):.3f}' for v in coef.tolist())
                print(
                    f'  Fitted linear edge scorer: pairs={int(learned_edge_scorer.get("train_pairs", 0))} '
                    f'| pos_rate={float(learned_edge_scorer.get("train_positive_rate", float("nan"))):.4f} '
                    f'| blend={float(args.edge_scorer_blend):.2f} '
                    f'| coef={coef_txt}'
                )
                _write_v4_log(
                    args,
                    dataset_name,
                    (
                        f'LinearEdgeScorer pairs={int(learned_edge_scorer.get("train_pairs", 0))}, '
                        f'pos_rate={float(learned_edge_scorer.get("train_positive_rate", float("nan"))):.4f}, '
                        f'blend={float(args.edge_scorer_blend):.2f}, coef={coef_txt}'
                    ),
                )

    final_encoder = split_encoder
    final_prototype_memory = split_prototype_memory
    if bool(getattr(args, 'full_train_retrain', True)):
        split_encoder.cpu()
        del split_encoder
        del split_val_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        full_identity_encoder = IdentityLabelEncoder(full_train_ds.metadata['identity'].fillna('').astype(str).tolist())
        final_epochs = max(
            int(best_epoch),
            int(getattr(args, 'final_min_epochs', 0)),
            int(args.backbone_freeze_epochs) + int(getattr(args, 'final_min_extra_after_unfreeze', 0)),
        )
        final_loader = make_train_loader(
            full_train_ds,
            train_transform,
            p=max(1, args.batch_size // args.k),
            k=args.k,
            num_workers=args.num_workers,
            identity_encoder=full_identity_encoder,
            seed=args.seed,
            image_preprocess=image_preprocess,
            group_keys=(
                full_train_ds.metadata['orientation'].fillna('').astype(str).tolist()
                if (use_salamander_orientation_sampling or use_lynx_orientation_sampling) and 'orientation' in full_train_ds.metadata.columns
                else None
            ),
            group_sampling_mode=(
                'diverse'
                if use_salamander_orientation_sampling
                else (
                    'prefer_same'
                    if use_lynx_orientation_sampling and str(getattr(args, 'lynx_orientation_pair_sampling_mode', 'soft')).strip().lower() == 'hard'
                    else ('prefer_same_soft' if use_lynx_orientation_sampling else 'diverse')
                )
            ),
            return_records=use_salamander_orientation_align,
        )
        final_encoder, final_input_size, _ = _create_encoder_bundle(
            dataset_name,
            embedding_dim=args.embedding_dim,
            device='cpu',
            gem_p=args.gem_p,
            backbone_variant=backbone_variant,
            salamander_multibranch=bool(getattr(args, 'salamander_multibranch', False)),
            salamander_aux_attention=bool(getattr(args, 'salamander_aux_attention', False)),
            salamander_aux_attention_weight=float(getattr(args, 'salamander_aux_attention_weight', 0.35)),
            salamander_stripe_parts=stripe_parts,
        )
        final_encoder.to(device)
        _ensure_lazy_projection(final_encoder, final_input_size, device)
        final_backbone = _extract_backbone_module(final_encoder)
        final_backbone_frozen = False
        if final_backbone is not None:
            _set_requires_grad(final_backbone, False)
            final_backbone_frozen = True
        final_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, final_encoder.parameters()),
            lr=best_lr,
            weight_decay=args.weight_decay,
        )
        final_scaler = torch.cuda.amp.GradScaler(enabled=('cuda' in device and torch.cuda.is_available()))
        full_train_labels_for_proto = full_identity_encoder.encode_series(
            full_train_ds.metadata['identity'].fillna('').astype(str).tolist()
        )
        full_active_train_labels = sorted(set(int(x) for x in full_train_labels_for_proto.tolist() if int(x) >= 0))
        prototype_memory_final = PrototypeMemory(
            active_labels=full_active_train_labels,
            embedding_dim=args.embedding_dim,
            momentum=args.ema_momentum,
            device=device,
        )
        print(
            f'  Re-training on full train set for {final_epochs} epochs with lr={best_lr:.1e} '
            f'(best_epoch={best_epoch}, final_min_epochs={int(getattr(args, "final_min_epochs", 0))}, '
            f'min_after_unfreeze={int(args.backbone_freeze_epochs) + int(getattr(args, "final_min_extra_after_unfreeze", 0))})'
        )
        _write_v4_log(
            args,
            dataset_name,
            (
                f'FullTrainRetrain lr={best_lr:.1e}, epochs={final_epochs}, '
                f'best_epoch={best_epoch}, final_min_epochs={int(getattr(args, "final_min_epochs", 0))}, '
                f'min_after_unfreeze={int(args.backbone_freeze_epochs) + int(getattr(args, "final_min_extra_after_unfreeze", 0))}'
            ),
        )
        for epoch in range(1, final_epochs + 1):
            final_encoder.train()
            total_loss = 0.0
            total_proto_nce = 0.0
            total_supcon = 0.0
            total_triplet = 0.0
            total_orientation_align = 0.0
            total_patch_consistency = 0.0
            total_orientation_pairs = 0.0
            orientation_pair_sim_sum = 0.0
            orientation_pair_sim_batches = 0
            patch_consistency_sim_sum = 0.0
            patch_consistency_batches = 0
            n_batches = 0
            for batch in final_loader:
                imgs, labels, batch_meta = _unpack_train_batch(batch)
                imgs = imgs.to(device)
                labels = labels.to(device)
                final_optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=('cuda' in device and torch.cuda.is_available())):
                    emb = final_encoder(imgs)
                    prototype_memory_final.update(emb.detach(), labels)
                    loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory_final, temperature=args.temperature)
                    loss_supcon = supervised_contrastive_loss(emb, labels, temperature=args.supcon_temperature)
                    loss_triplet = batch_hard_triplet_loss(
                        emb,
                        labels,
                        margin=float(getattr(args, 'triplet_margin', 0.2)),
                    )
                    loss_orientation_align = emb.sum() * 0.0
                    loss_patch_consistency = emb.sum() * 0.0
                    patch_consistency_stats = {'mean_cos': float('nan'), 'sample_count': 0.0}
                    if use_salamander_orientation_align:
                        orientation_codes = _batch_orientation_codes(batch_meta, device=labels.device)
                        loss_orientation_align, orientation_stats = salamander_cross_orientation_alignment_loss(
                            emb,
                            labels,
                            orientation_codes,
                            target_similarity=float(getattr(args, 'salamander_orientation_align_target', 0.75)),
                        )
                    else:
                        orientation_stats = {'pair_count': 0.0, 'pair_mean_sim': float('nan')}
                    if (
                        str(dataset_name) == 'LynxID2025'
                        and float(getattr(args, 'lynx_patch_consistency_weight', 0.0)) > 0.0
                    ):
                        aux_outputs = _get_encoder_aux_outputs(final_encoder)
                        if aux_outputs:
                            loss_patch_consistency, patch_consistency_stats = lynx_patch_consistency_loss(aux_outputs)
                    loss = (
                        float(args.proto_weight) * loss_proto_nce
                        + float(args.supcon_weight) * loss_supcon
                        + float(getattr(args, 'triplet_weight', 0.0)) * loss_triplet
                        + float(getattr(args, 'salamander_orientation_align_weight', 0.0)) * loss_orientation_align
                        + float(getattr(args, 'lynx_patch_consistency_weight', 0.0)) * loss_patch_consistency
                    )
                final_scaler.scale(loss).backward()
                final_scaler.step(final_optimizer)
                final_scaler.update()
                total_loss += float(loss.item())
                total_proto_nce += float(loss_proto_nce.item())
                total_supcon += float(loss_supcon.item())
                total_triplet += float(loss_triplet.item())
                total_orientation_align += float(loss_orientation_align.item())
                total_patch_consistency += float(loss_patch_consistency.item())
                total_orientation_pairs += float(orientation_stats['pair_count'])
                if not np.isnan(float(orientation_stats['pair_mean_sim'])):
                    orientation_pair_sim_sum += float(orientation_stats['pair_mean_sim'])
                    orientation_pair_sim_batches += 1
                if not np.isnan(float(patch_consistency_stats['mean_cos'])):
                    patch_consistency_sim_sum += float(patch_consistency_stats['mean_cos'])
                    patch_consistency_batches += 1
                n_batches += 1
            if epoch % args.log_every == 0 or epoch == final_epochs:
                avg_loss = total_loss / max(1, n_batches)
                avg_proto_nce = total_proto_nce / max(1, n_batches)
                avg_supcon = total_supcon / max(1, n_batches)
                avg_triplet = total_triplet / max(1, n_batches)
                avg_orientation_align = total_orientation_align / max(1, n_batches)
                avg_patch_consistency = total_patch_consistency / max(1, n_batches)
                avg_orientation_pairs = total_orientation_pairs / max(1, n_batches)
                avg_orientation_pair_sim = orientation_pair_sim_sum / max(1, orientation_pair_sim_batches)
                avg_patch_pair_sim = patch_consistency_sim_sum / max(1, patch_consistency_batches)
                print(
                    f'  final lr={best_lr:.1e} epoch {epoch}/{final_epochs} loss={avg_loss:.4f} '
                    f'ProtoNCE={avg_proto_nce:.4f} SupCon={avg_supcon:.4f} Triplet={avg_triplet:.4f} '
                    f'OrientAlign={avg_orientation_align:.4f} PatchCons={avg_patch_consistency:.4f} '
                    f'cross_orient_pairs/batch={avg_orientation_pairs:.2f} '
                    f'cross_orient_sim={avg_orientation_pair_sim:.4f} '
                    f'patch_branch_cos={avg_patch_pair_sim:.4f}'
                )
            if final_backbone_frozen and epoch == backbone_unfreeze_epoch:
                final_backbone_lr = 0.2 * best_lr if use_scaled_backbone_lr else best_lr
                unfreeze_names = _add_backbone_unfreeze_param_group(
                    final_optimizer,
                    backbone=final_backbone,
                    mode=str(getattr(args, 'backbone_unfreeze_mode', 'full_backbone')),
                    lr=final_backbone_lr,
                    weight_decay=float(args.weight_decay),
                )
                prefix = '  ' if use_scaled_backbone_lr else '  (default) '
                print(
                    f'{prefix}Unfroze final backbone after {backbone_unfreeze_epoch} epochs '
                    f'(mode={str(getattr(args, "backbone_unfreeze_mode", "full_backbone"))}, '
                    f'modules={",".join(unfreeze_names) if unfreeze_names else "none"}, '
                    f'backbone_lr={final_backbone_lr:.1e})'
                )
                final_backbone_frozen = False
        final_model_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_discovery_fulltrain.pth')
        final_proto_path = os.path.join(dataset_dir, f'prototype_memory_{dataset_name}_discovery_fulltrain.pth')
        torch.save({k: v.cpu().clone() for k, v in final_encoder.state_dict().items()}, final_model_path)
        torch.save(prototype_memory_final.state_dict(), final_proto_path)
        print(f'  Saved full-train encoder -> {final_model_path}')
        print(f'  Saved full-train prototype memory -> {final_proto_path}')
        _write_v4_log(args, dataset_name, f'FullTrainEncoder path={final_model_path}')
        _write_v4_log(args, dataset_name, f'FullTrainPrototypeMemory path={final_proto_path}')
        final_encoder.eval()
        final_prototype_memory = prototype_memory_final
        if bool(getattr(args, 'learn_edge_scorer', False)):
            retrain_val_cache = prepare_discovery_cache_from_dataset(
                encoder=final_encoder,
                wl_dataset=val_cluster_ds,
                transform=eval_transform,
                identity_encoder=identity_encoder,
                image_preprocess=image_preprocess,
                device=device,
                eval_batch_size=args.eval_batch_size,
                num_workers=args.num_workers,
                seed=int(args.seed),
                eval_hflip_tta=bool(getattr(args, 'eval_hflip_tta', False)),
                enable_salamander_pair_verifier=bool(getattr(args, 'salamander_pair_verifier', False)),
                salamander_pair_image_size=int(getattr(args, 'salamander_pair_image_size', 96)),
                secondary_backbone=str(getattr(args, 'secondary_backbone', 'none')),
                secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
                secondary_backbone_batch_size=int(getattr(args, 'secondary_backbone_batch_size', 16)),
                secondary_backbone_apply_preprocess=bool(getattr(args, 'secondary_backbone_apply_preprocess', False)),
            )
            if retrain_val_cache is not None:
                learned_edge_scorer = fit_linear_edge_scorer_from_cache(
                    cache=retrain_val_cache,
                    qe_k=int(discovery_params['qe_k']),
                    qe_alpha=float(args.qe_alpha),
                    reranker=reranker,
                    rerank_topk=int(args.rerank_topk),
                    rerank_alpha_ss=float(args.rerank_alpha_ss),
                    residual_mutual_topk=int(args.residual_mutual_topk),
                    graph_min_confidence=float(args.graph_min_confidence),
                    edge_feature_normalization=str(args.edge_feature_normalization),
                    edge_weight_global_strength=float(args.edge_weight_global_strength),
                    edge_weight_global_margin=float(args.edge_weight_global_margin),
                    edge_weight_reciprocal=float(args.edge_weight_reciprocal),
                    edge_weight_local=float(args.edge_weight_local),
                    local_gate_threshold=float(getattr(args, 'local_gate_threshold', 0.50)),
                    recip_only_threshold_bonus=float(args.recip_only_threshold_bonus),
                    recip_no_local_threshold_bonus=float(getattr(args, 'recip_no_local_threshold_bonus', 0.0)),
                    edge_scorer_max_pairs=int(args.edge_scorer_max_pairs),
                    edge_scorer_min_positive_pairs=int(args.edge_scorer_min_positive_pairs),
                    bridge_suppression_giant_ratio=float(getattr(args, 'bridge_suppression_giant_ratio', 0.0)),
                    bridge_suppression_threshold_penalty=float(getattr(args, 'bridge_suppression_threshold_penalty', 0.0)),
                    bridge_suppression_overlap_max=float(getattr(args, 'bridge_suppression_overlap_max', 0.22)),
                    salamander_pair_topk=int(getattr(args, 'salamander_pair_topk', 12)),
                    secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
                    embedding_postprocess=str(getattr(args, 'embedding_postprocess', 'none')),
                    embedding_postprocess_dim=int(getattr(args, 'embedding_postprocess_dim', 0)),
                    embedding_postprocess_reg=float(getattr(args, 'embedding_postprocess_reg', 1e-4)),
                    embedding_fusion_mode=str(getattr(args, 'embedding_fusion_mode', 'none')),
                    embedding_fusion_weight=float(getattr(args, 'embedding_fusion_weight', 0.5)),
                )
                if learned_edge_scorer is not None:
                    coef = np.asarray(learned_edge_scorer.get('coef', np.zeros((0,), dtype=np.float32)), dtype=np.float32)
                    coef_txt = ','.join(f'{float(v):.3f}' for v in coef.tolist())
                    print(
                        f'  Refit linear edge scorer after full-train retrain: '
                        f'pairs={int(learned_edge_scorer.get("train_pairs", 0))} '
                        f'| pos_rate={float(learned_edge_scorer.get("train_positive_rate", float("nan"))):.4f} '
                        f'| blend={float(args.edge_scorer_blend):.2f} '
                        f'| coef={coef_txt}'
                    )
                    _write_v4_log(
                        args,
                        dataset_name,
                        (
                            f'LinearEdgeScorerRefit pairs={int(learned_edge_scorer.get("train_pairs", 0))}, '
                            f'pos_rate={float(learned_edge_scorer.get("train_positive_rate", float("nan"))):.4f}, '
                            f'blend={float(args.edge_scorer_blend):.2f}, coef={coef_txt}'
                        ),
                    )
            del retrain_val_cache
    else:
        del split_val_cache
        print('  Full-train retraining disabled; using best split checkpoint directly for test inference.')

    print(
        f'  Final discovery params: backend={_display_cluster_backend_name(discovery_params["cluster_backend"])}, '
        f'eps={discovery_params["cluster_eps"]:.3f}, k={int(discovery_params["qe_k"])}'
    )
    _write_v4_log(
        args,
        dataset_name,
        (
            f'FinalDiscoveryParams backend={_display_cluster_backend_name(discovery_params["cluster_backend"])}, '
            f'eps={float(discovery_params["cluster_eps"]):.3f}, qe_k={int(discovery_params["qe_k"])}'
        ),
    )
    generate_test_clusters_pure_discovery(
        encoder=final_encoder,
        dataset_full=dataset_full,
        dataset_name=dataset_name,
        transform=eval_transform,
        args=args,
        cluster_eps=float(discovery_params['cluster_eps']),
        qe_k=int(discovery_params['qe_k']),
        cluster_backend=str(discovery_params['cluster_backend']),
        learned_edge_scorer=learned_edge_scorer,
        prototype_memory=final_prototype_memory,
        image_preprocess=image_preprocess,
    )
    final_encoder.cpu()
    del final_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return
