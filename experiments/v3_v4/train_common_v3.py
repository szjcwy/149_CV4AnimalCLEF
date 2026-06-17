import os
import gc
import argparse
import random
import contextlib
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
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch import amp
from transformers import AutoModel
from wildlife_datasets.datasets import AnimalCLEF2026
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering
from warnings import filterwarnings
from local_rerank_v3 import LocalFeatureReranker, fuse_similarity_with_local_rerank
filterwarnings("ignore")

# Only apply backbone lr scaling on the MegaDescriptor (Salamander/SeaTurtle) datasets.
MEGADESCRIPTOR_DATASETS = {'SalamanderID2025', 'SeaTurtleID2022'}
# conda activate /data2/CL/conda_envs/ssls
#  cd /data2/CL/AnimalCLEF

class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        # Weighted mean pooling as attention: focuses on more salient local regions
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1. / self.p)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--root', type=str, default='/data2/CL/AnimalCLEF/animal-clef-2026')
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr-grid', type=str, default='')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--embedding-dim', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--k', type=int, default=2, help='k for PKSampler')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--pin-memory', dest='pin_memory', action='store_true')
    parser.add_argument('--no-pin-memory', dest='pin_memory', action='store_false')
    parser.add_argument('--persistent-workers', dest='persistent_workers', action='store_true')
    parser.add_argument('--no-persistent-workers', dest='persistent_workers', action='store_false')
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--eps-candidates', type=str, default='')
    parser.add_argument('--save-submission', action='store_true')
    parser.add_argument('--backbone-freeze-epochs', type=int, default=5)
    parser.add_argument('--final-min-epochs', type=int, default=0)
    parser.add_argument('--final-min-extra-after-unfreeze', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    # default to saving submission without requiring an explicit flag
    parser.set_defaults(save_submission=True)
    parser.add_argument('--out-dir', type=str, default='/data2/CL/AnimalCLEF/experiment0308')
    parser.add_argument('--log-every', type=int, default=5)
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--val-frac', type=float, default=0.15)
    parser.add_argument('--ema-momentum', type=float, default=0.95, help='EMA momentum for prototype updates')
    parser.add_argument('--proto-lambda', type=float, default=0.0, help='Reserved weight for prototype separation loss (disabled by default)')
    parser.add_argument('--proto-margin', type=float, default=0.25, help='Reserved margin for prototype separation loss')
    # QE params
    parser.add_argument('--qe-k-candidates', type=str, default='3,5,10', help='QE neighbors tuning grid')
    parser.add_argument('--qe-alpha', type=float, default=0.5, help='QE fusion coefficient')
    parser.add_argument('--gem-p', type=float, default=1.0, help='GeM pooling power (1.0 = AvgPool, >1 = Focal Attention)')
    parser.add_argument('--rerank-backend', type=str, default='none', choices=['none', 'aliked_lightglue'])
    parser.add_argument('--rerank-topk', type=int, default=20)
    parser.add_argument('--rerank-topid', type=int, default=5)
    parser.add_argument('--rerank-alpha-ss', type=float, default=0.05)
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
    parser.add_argument('--discovery-cluster-backend', type=str, default='single_link', choices=['single_link', 'average_link'])
    parser.add_argument('--discovery-mutual-topk', type=int, default=0)
    parser.add_argument('--discovery-min-sim', type=float, default=0.0)
    parser.set_defaults(pin_memory=True, persistent_workers=True)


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


def _amp_enabled(device: str) -> bool:
    return bool('cuda' in str(device) and torch.cuda.is_available())


def _make_grad_scaler(device: str):
    enabled = _amp_enabled(device)
    grad_scaler_cls = getattr(amp, 'GradScaler', None)
    if grad_scaler_cls is not None:
        return grad_scaler_cls(enabled=enabled)
    cuda_amp = getattr(torch.cuda, 'amp', None)
    if cuda_amp is not None and hasattr(cuda_amp, 'GradScaler'):
        return cuda_amp.GradScaler(enabled=enabled)
    return None


def _autocast_context(device: str):
    if not _amp_enabled(device):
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
        return pm

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        features = F.normalize(features.detach(), dim=1)
        labels = labels.detach().long()
        unique = torch.unique(labels)
        for label in unique.tolist():
            slot = self.slot_by_label.get(int(label))
            if slot is None:
                continue
            mask = (labels == int(label))
            if not torch.any(mask):
                continue
            batch_proto = features[mask].mean(dim=0)
            batch_proto = batch_proto / (batch_proto.norm() + 1e-12)
            if self.initialized[slot]:
                mixed = self.momentum * self.prototypes[slot] + (1.0 - self.momentum) * batch_proto
                self.prototypes[slot] = mixed / (mixed.norm() + 1e-12)
            else:
                self.prototypes[slot] = batch_proto
                self.initialized[slot] = True

    def logits(self, features: torch.Tensor, temperature: float) -> Tuple[torch.Tensor, torch.Tensor]:
        valid_mask = self.initialized
        if not torch.any(valid_mask):
            raise RuntimeError('PrototypeMemory has no initialized prototypes yet')
        proto = self.prototypes[valid_mask]
        labels = self.active_labels[valid_mask]
        feats = F.normalize(features, dim=1)
        logits = torch.matmul(feats, proto.t()) / temperature
        return logits, labels

    def normalized_prototypes(self) -> Tuple[torch.Tensor, torch.Tensor]:
        valid_mask = self.initialized
        proto = self.prototypes[valid_mask]
        labels = self.active_labels[valid_mask]
        return proto, labels


# 替换原有的 proto_nce_loss 函数
def proto_nce_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototype_memory: PrototypeMemory,
    temperature: float, # 保留该参数以兼容你的接口，但内部将使用 ArcFace 的 scale
) -> torch.Tensor:
    import math
    # ArcFace 超参数
    scale = 30.0 
    margin = 0.30 
    
    # 强制 temperature=1.0 获取原始的 Cosine Similarity
    logits, proto_labels = prototype_memory.logits(features, temperature=1.0)
    
    label_to_col = {int(lbl): i for i, lbl in enumerate(proto_labels.tolist())}
    target_idx =[label_to_col.get(int(lbl), -1) for lbl in labels.tolist()]
    valid = torch.tensor([x >= 0 for x in target_idx], dtype=torch.bool, device=features.device)
    
    if not torch.any(valid):
        return features.sum() * 0.0
        
    target = torch.tensor([x for x in target_idx if x >= 0], dtype=torch.long, device=features.device)
    cosine = logits[valid]
    
    # --- ArcFace Margin 逻辑 ---
    sine = torch.sqrt(1.0 - torch.pow(cosine, 2).clamp(0, 1))
    phi = cosine * math.cos(margin) - sine * math.sin(margin)
    
    # 保证单调性的阈值
    th = math.cos(math.pi - margin)
    mm = math.sin(math.pi - margin) * margin
    phi = torch.where(cosine > th, phi, cosine - mm)
    
    one_hot = torch.zeros_like(cosine)
    one_hot.scatter_(1, target.view(-1, 1), 1)
    
    # 组合施加了 margin 的 target logit 和原始的 non-target logit
    output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
    output *= scale
    
    return F.cross_entropy(output, target)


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


class WildlifeTorchDataset(Dataset):
    def __init__(self, wl_dataset, transform=None, identity_encoder: Optional[IdentityLabelEncoder] = None):
        self.ds = wl_dataset
        self.transform = transform
        underlying = getattr(wl_dataset, 'transform', None)
        if underlying is not None:
            # avoid double transform application
            self.transform = None
        ids = self.ds.metadata['identity'].fillna('').astype(str).tolist()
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
            if self.transform is not None:
                img_t = self.transform(img)
            else:
                img_t = T.ToTensor()(img)
        label = int(self.labels[idx])
        return img_t, label


def build_transform(input_size: int, is_training: bool = False) -> T.Compose:
    if is_training:
        return T.Compose([
            T.RandomResizedCrop(input_size, scale=(0.9, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    return T.Compose([
        T.Resize((input_size, input_size)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def _extract_backbone_module(encoder: nn.Module) -> Optional[nn.Module]:
    if isinstance(encoder, nn.Sequential) and len(encoder) > 0:
        return encoder[0]
    if hasattr(encoder, 'hf'):
        return getattr(encoder, 'hf')
    return None


def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad = requires_grad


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


def create_encoder_for_name(name: str, embedding_dim: int = 256, device: str = 'cpu', gem_p: float = 1.0):
    if name in ['SalamanderID2025', 'SeaTurtleID2022']:
        backbone = timm.create_model('hf-hub:BVRA/MegaDescriptor-L-384', pretrained=True, num_classes=0, global_pool='avg')
        backbone_out = backbone.num_features
        encoder = nn.Sequential(
            backbone,
            nn.Linear(backbone_out, embedding_dim),
        )
        return encoder.to(device), 384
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

                if out.dim() > 2:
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
        return encoder.to(device), 512
    else:
        backbone = timm.create_model('resnet50', pretrained=True, num_classes=0, global_pool='avg')
        backbone_out = backbone.num_features
        encoder = nn.Sequential(
            backbone,
            nn.Linear(backbone_out, embedding_dim),
        )
        return encoder.to(device), 224


def run_dbscan(similarity: np.ndarray, eps: float) -> np.ndarray:
    # Compatibility shim: in v2, discovery uses constrained hierarchical clustering.
    sim_threshold = 1.0 - float(eps)
    return run_constrained_hclust(similarity, threshold=sim_threshold)


def relabel_negatives(labels: Sequence[int]) -> np.ndarray:
    return np.array(labels, dtype=int)


def split_train_val(ds, open_frac: float, seed: int = 42):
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
        if len(indices) >= 2:
            val_idx = rng.choice(indices)
            val_known_indices.append(val_idx)
            train_indices.extend([i for i in indices if i != val_idx])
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
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            emb = encoder(imgs)
            emb = F.normalize(emb, dim=1).cpu().numpy()
            feats.append(emb)
    if not feats:
        return np.zeros((0, 0))
    return np.vstack(feats)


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


class PKSampler(torch.utils.data.Sampler):
    """
    Sampler that ensures each batch contains P identities, and each identity has K samples.
    """
    def __init__(self, labels: np.ndarray, p: int = 8, k: int = 2):
        self.p = p
        self.k = k
        self.labels = labels
        self.label_to_indices = {}
        for idx, lbl in enumerate(labels):
            if lbl not in self.label_to_indices:
                self.label_to_indices[lbl] = []
            self.label_to_indices[lbl].append(idx)
        self.unique_labels = list(self.label_to_indices.keys())
        self.batch_size = p * k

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
                indices = self.label_to_indices[lbl]
                # Sample K indices (with replacement if identity has fewer than K images)
                if len(indices) >= self.k:
                    batch_indices.extend(random.sample(indices, self.k))
                else:
                    batch_indices.extend(random.choices(indices, k=self.k))
            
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
                      prefetch_factor: int = 2):
    ds.set_transform(transform)
    torch_ds = WildlifeTorchDataset(ds, identity_encoder=identity_encoder)
    sampler = PKSampler(torch_ds.labels, p=p, k=k)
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
                prefetch_factor: int = 2):
    ds.set_transform(transform)
    generator = None
    worker_init_fn = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        worker_init_fn = _seed_worker
    return DataLoader(
        WildlifeTorchDataset(ds, identity_encoder=identity_encoder),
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
    sample_records = _records_from_loader_dataset(val_loader.dataset)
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
    prototype_memory: PrototypeMemory,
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
) -> Tuple[Optional[float], Optional[float], Optional[int], Optional[Dict[str, Any]]]:
    if val_loader is None:
        return None, None, None, None
    proto, proto_labels = prototype_memory.normalized_prototypes()
    if proto.shape[0] == 0:
        return None, None, None, None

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
    masked_sample_mask = val_labels >= 0
    if mask_ratio > 0:
        masked_id_set = set(np.unique(proto_labels.detach().cpu().numpy().astype(int)[masked_proto_labels < 0]).tolist())
        masked_sample_mask = np.array([int(lbl) in masked_id_set for lbl in val_labels.tolist()], dtype=bool)
    else:
        masked_sample_mask = np.zeros_like(val_labels, dtype=bool)

    # Traversal Suggestion: Outer loop k, inner loop eps for efficient similarity re-computation
    for k in k_candidates:
        feats_qe = query_expansion(raw_feats, k=k, alpha=alpha)
        proto_np = proto.detach().cpu().numpy()
        all_nodes = np.vstack([proto_np, feats_qe])
        sim = all_nodes.dot(all_nodes.T)
        anchor_ids = np.concatenate([
            masked_proto_labels,
            -np.ones((feats_qe.shape[0],), dtype=int),
        ])
        sim_eval_base, rerank_stats = _maybe_fuse_unified_similarity(
            sim,
            sample_records=sample_records,
            proto_labels=masked_proto_labels,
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
            if bool(prototype_first_route):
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
            debug_metrics.update(_summarize_proto_scores(sim_eval_base[proto_np.shape[0]:, :proto_np.shape[0]]))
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
    discovery_cluster_backend: str = 'single_link',
    discovery_mutual_topk: int = 0,
    discovery_min_sim: float = 0.0,
) -> None:
    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    if len(test_ds) == 0:
        print(f'  No test samples for {dataset_name}, skipping test clustering')
        return

    if prototype_memory is None:
        proto = torch.zeros((0, 0), dtype=torch.float32, device=args.device)
        proto_labels = torch.zeros((0,), dtype=torch.int64, device=args.device)
        print(f'  No prototype memory for {dataset_name}; running pure discovery on v2.1 graph.')
    else:
        proto, proto_labels = prototype_memory.normalized_prototypes()
        if proto.shape[0] == 0:
            print(f'  Warning: no initialized prototypes for {dataset_name}, all samples go discovery.')

    # 1. Extract Test Features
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
    test_records = _metadata_to_records(test_ds.metadata)

    # 2. Unified constrained clustering on [prototypes + all test samples]
    proto_np = proto.detach().cpu().numpy()
    n_proto = int(proto_np.shape[0])
    if n_proto > 0:
        all_nodes = np.vstack([proto_np, test_feats_qe])
        anchor_ids = np.concatenate([
            proto_labels.detach().cpu().numpy().astype(int),
            -np.ones((test_feats_qe.shape[0],), dtype=int),
        ])
    else:
        all_nodes = test_feats_qe
        anchor_ids = -np.ones((test_feats_qe.shape[0],), dtype=int)

    sim_all = all_nodes.dot(all_nodes.T)
    sim_all, rerank_stats = _maybe_fuse_unified_similarity(
        sim_all,
        sample_records=test_records,
        proto_labels=anchor_ids[:n_proto] if n_proto > 0 else np.zeros((0,), dtype=int),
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
    route_debug: Dict[str, Any] = {}
    if n_proto <= 0:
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

    # 3. Convert clustering result to submission labels
    final_labels = [None] * len(test_ds)
    cluster_to_submission_id: Dict[int, int] = {}
    next_new_id = int(proto_labels.max().item()) + 1 if n_proto > 0 else 0
    unique_sample_clusters = np.unique(sample_cluster_labels)

    for c in unique_sample_clusters:
        c_int = int(c)
        if n_proto > 0:
            anchor_members = np.where(cluster_labels_all[:n_proto] == c_int)[0]
            if anchor_members.size > 0:
                # By cannot-link design, at most one unique prototype label should exist.
                anchor_label = int(proto_labels[int(anchor_members[0])].item())
                cluster_to_submission_id[c_int] = anchor_label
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
        anchor_labels_for_union=anchor_ids,
    )
    debug_metrics.update(route_debug)
    debug_metrics.update(rescue_stats)
    if n_proto > 0 and test_feats_qe.size > 0:
        proto_sim = sim_all[n_proto:, :n_proto]
        if proto_sim.shape[1] == 1:
            top1_proto = proto_sim[:, 0].astype(np.float32)
            proto_margin = np.zeros_like(top1_proto, dtype=np.float32)
        else:
            order = np.argsort(proto_sim, axis=1)
            top1_proto = proto_sim[np.arange(proto_sim.shape[0]), order[:, -1]].astype(np.float32)
            top2_proto = proto_sim[np.arange(proto_sim.shape[0]), order[:, -2]].astype(np.float32)
            proto_margin = top1_proto - top2_proto
    else:
        top1_proto = np.zeros((len(test_ds),), dtype=np.float32)
        proto_margin = np.zeros((len(test_ds),), dtype=np.float32)
    debug_metrics.update(_summarize_proto_scores(sim_all[n_proto:, :n_proto] if n_proto > 0 else np.zeros((len(test_ds), 0), dtype=np.float32)))

    print(
        f'  Unified constrained clustering: {len(test_ds)} samples -> '
        f'{len(unique_sample_clusters)} clusters (eps={cluster_eps:.3f}, qe_k={k}, qe_alpha={alpha})'
    )
    print(f'  V2 InferenceDebug -> samples={len(test_ds)} | eps={cluster_eps:.3f} | qe_k={k} | qe_alpha={alpha}')
    for line in _format_unified_debug_block('Infer', debug_metrics):
        print(line)
    print(
        f'  Infer Discovery -> backend={debug_metrics.get("discovery_backend", "single_link")} '
        f'| kept_pairs={int(debug_metrics.get("discovery_kept_pairs", 0))}'
    )
    if rerank_stats is not None:
        print(
            f'  V2 LocalFusion: ss_pairs={int(getattr(rerank_stats, "sample_sample_pairs", 0))} '
            f'| sid_pairs={int(getattr(rerank_stats, "sample_identity_pairs", 0))} '
            f'| avg_local_calls={float(getattr(rerank_stats, "avg_local_calls_per_sample", 0.0)):.2f} '
            f'| alpha_ss={float(rerank_alpha_ss):.2f} '
            f'| alpha_id={float(rerank_alpha_id):.2f} '
            f'| sid_agg={str(identity_local_agg)} '
            f'| sid_topk={int(identity_local_topk)}'
        )

    if args.save_submission:
        df = pd.DataFrame({
            'image_id': test_ds.metadata['image_id'].values, 
            'cluster': final_labels
        })
        fn = os.path.join(args.out_dir, f'submission_{dataset_name}_unified_hclust.csv')
        df.to_csv(fn, index=False)
        print(f'   Saved hybrid submission to {fn}')


def run_dataset_training(args, dataset_name: str, input_size: int, lr_defaults: Sequence[float], eps_defaults: Sequence[float]) -> None:
    device = args.device if args.device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    args.device = device
    hf_endpoint = configure_hf_endpoint(getattr(args, 'hf_endpoint', None))
    seed_everything(int(args.seed))
    os.makedirs(args.out_dir, exist_ok=True)
    dataset_dir = os.path.join(args.out_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    args.dataset_dir = dataset_dir

    use_scaled_backbone_lr = dataset_name in MEGADESCRIPTOR_DATASETS
    print(f'Training {dataset_name} with device {device}')
    print(f'Using Hugging Face endpoint: {hf_endpoint}')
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
    identity_encoder = IdentityLabelEncoder(dataset_full.metadata['identity'])
    train_split = dataset_full.get_subset(dataset_full.df['split'] == 'train')
    train_ds = train_split.get_subset(train_split.df['dataset'] == dataset_name)
    if len(train_ds) == 0:
        print(f'No training samples for {dataset_name}; aborting')
        return
    train_ds, val_known_ds, val_unknown_ds = split_train_val(train_ds, args.val_frac)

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
    eval_eps_triplet = select_eval_eps_triplet(eps_values)
    eval_cluster_eps = eval_eps_triplet[len(eval_eps_triplet) // 2]
    print(f'  Eval eps triplet for model selection: {[round(x, 4) for x in eval_eps_triplet]}')
    qe_k_candidates = [int(x) for x in str(args.qe_k_candidates).split(',') if x.strip()]
    if not qe_k_candidates:
        qe_k_candidates = [0]
    eval_qe_k = int(qe_k_candidates[0])

    train_transform = build_transform(input_size, is_training=True)
    eval_transform = build_transform(input_size, is_training=False)
    val_known_loader = None
    val_unknown_loader = None
    val_all_loader = None
    val_known_torch = None
    val_unknown_torch = None
    if val_known_ds is not None and len(val_known_ds) > 0:
        val_known_ds.set_transform(None)
        val_known_torch = WildlifeTorchDataset(val_known_ds, transform=eval_transform, identity_encoder=identity_encoder)
        val_known_loader = DataLoader(
            val_known_torch,
            batch_size=args.eval_batch_size,
            shuffle=False,
            worker_init_fn=_seed_worker if args.seed is not None else None,
            generator=(torch.Generator().manual_seed(int(args.seed)) if args.seed is not None else None),
            **_loader_runtime_kwargs(
                num_workers=args.num_workers,
                pin_memory=bool(args.pin_memory),
                persistent_workers=bool(args.persistent_workers),
                prefetch_factor=int(args.prefetch_factor),
            ),
        )
    if val_unknown_ds is not None and len(val_unknown_ds) > 0:
        val_unknown_ds.set_transform(None)
        val_unknown_torch = WildlifeTorchDataset(val_unknown_ds, transform=eval_transform, identity_encoder=identity_encoder)
        val_unknown_loader = DataLoader(
            val_unknown_torch,
            batch_size=args.eval_batch_size,
            shuffle=False,
            worker_init_fn=_seed_worker if args.seed is not None else None,
            generator=(torch.Generator().manual_seed(int(args.seed)) if args.seed is not None else None),
            **_loader_runtime_kwargs(
                num_workers=args.num_workers,
                pin_memory=bool(args.pin_memory),
                persistent_workers=bool(args.persistent_workers),
                prefetch_factor=int(args.prefetch_factor),
            ),
        )
    if val_known_torch is not None and val_unknown_torch is not None:
        val_all_loader = DataLoader(
            ConcatDataset([val_known_torch, val_unknown_torch]),
            batch_size=args.eval_batch_size,
            shuffle=False,
            worker_init_fn=_seed_worker if args.seed is not None else None,
            generator=(torch.Generator().manual_seed(int(args.seed)) if args.seed is not None else None),
            **_loader_runtime_kwargs(
                num_workers=args.num_workers,
                pin_memory=bool(args.pin_memory),
                persistent_workers=bool(args.persistent_workers),
                prefetch_factor=int(args.prefetch_factor),
            ),
        )
    elif val_known_loader is not None:
        val_all_loader = val_known_loader
    elif val_unknown_loader is not None:
        val_all_loader = val_unknown_loader

    train_labels_for_proto = identity_encoder.encode_series(train_ds.metadata['identity'].fillna('').astype(str).tolist())
    active_train_labels = sorted(set(int(x) for x in train_labels_for_proto.tolist() if int(x) >= 0))

    best_lr: Optional[float] = None
    best_state_overall: Optional[dict] = None
    best_proto_state_overall: Optional[dict] = None
    best_epoch_overall: Optional[int] = None
    
    # Track all evaluation results; v2 selection is based on unified val-gap.
    eval_records = []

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
            identity_encoder=identity_encoder,
            seed=args.seed,
            pin_memory=bool(args.pin_memory),
            persistent_workers=bool(args.persistent_workers),
            prefetch_factor=int(args.prefetch_factor),
        )
        encoder, encoder_input_size = create_encoder_for_name(dataset_name, embedding_dim=args.embedding_dim, device='cpu', gem_p=args.gem_p)
        encoder.to(device)
        _ensure_lazy_projection(encoder, encoder_input_size, device)
        backbone_module = _extract_backbone_module(encoder)
        backbone_frozen = False
        if backbone_module is not None:
            _set_requires_grad(backbone_module, False)
            backbone_frozen = True
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, encoder.parameters()), lr=lr, weight_decay=args.weight_decay)
        scaler = _make_grad_scaler(device)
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
            n_batches = 0
            for imgs, labels in train_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                if scaler is not None:
                    with _autocast_context(device):
                        emb = encoder(imgs)
                        prototype_memory.update(emb.detach(), labels)
                        loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory, temperature=args.temperature)
                        loss = loss_proto_nce
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    emb = encoder(imgs)
                    prototype_memory.update(emb.detach(), labels)
                    loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory, temperature=args.temperature)
                    loss = loss_proto_nce
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item()
                total_proto_nce += float(loss_proto_nce.item())
                n_batches += 1
            if epoch % args.log_every == 0 or epoch == args.epochs:
                avg_loss = total_loss / max(1, n_batches)
                avg_proto_nce = total_proto_nce / max(1, n_batches)
                print(f'  lr={lr:.1e} epoch {epoch}/{args.epochs} loss={avg_loss:.4f} ProtoNCE={avg_proto_nce:.4f}')
                if (epoch % 5 == 0 or epoch == args.epochs):
                    exemplar_bank_eval = None
                    if (
                        reranker is not None
                        and reranker.is_enabled()
                        and float(args.rerank_alpha_id) > 0.0
                        and int(args.rerank_topid) > 0
                    ):
                        exemplar_bank_eval = build_identity_exemplar_bank(
                            encoder=encoder,
                            wl_dataset=train_ds,
                            transform=eval_transform,
                            identity_encoder=identity_encoder,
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
                    )
                    val_known_proto_nce = compute_val_known_proto_nce(
                        encoder,
                        val_known_loader,
                        prototype_memory,
                        device,
                        temperature=args.temperature,
                    )
                    if val_gap is not None:
                        state_cpu = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
                        proto_state_cpu = prototype_memory.state_dict()
                        print(
                            f'   ValGapMean@3eps(ARI): {val_gap:.4f} '
                            f'| valKnown ProtoNCE: {val_known_proto_nce if val_known_proto_nce is not None else float("nan"):.4f} '
                            f'| eval_eps_set: {[round(x, 3) for x in eval_eps_triplet]} '
                            f'| per_eps: {[round(val_gap_per_eps.get(float(x), float("nan")), 4) for x in eval_eps_triplet]} '
                            f'| eval_qe_k: {eval_qe_k} '
                            f'| Epoch {epoch}'
                        )
                        eval_records.append({
                            'lr': lr,
                            'epoch': epoch,
                            'val_gap': float(val_gap),
                            'val_gap_per_eps': {float(k): float(v) for k, v in val_gap_per_eps.items()},
                            'val_known_proto_nce': float(val_known_proto_nce if val_known_proto_nce is not None else np.nan),
                            'state': state_cpu,
                            'proto_state': proto_state_cpu,
                        })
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
        del optimizer
        if scaler is not None:
            del scaler
        del prototype_memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not eval_records:
        print(f'No evaluation records found for {dataset_name}; skipping')
        return

    eval_records.sort(key=lambda x: x['val_gap'], reverse=True)
    best_record = eval_records[0]
    
    best_lr = best_record['lr']
    best_epoch_overall = best_record['epoch']
    best_state_overall = best_record['state']
    best_proto_state_overall = best_record['proto_state']
    
    print('  Selection Strategy: Best unified ValGap(ARI)')
    
    # Simple assignment avoiding redundancy
    best_lr, best_epoch_overall = best_record['lr'], best_record['epoch']
    best_state_overall = best_record['state']
    best_proto_state_overall = best_record['proto_state']
    
    print(
        f'  Overall Best -> LR: {best_lr:.1e}, Epoch: {best_epoch_overall}, '
        f'ValGapMean@3eps(ARI): {best_record["val_gap"]:.4f}, '
        f'valKnown ProtoNCE: {best_record["val_known_proto_nce"]:.4f}'
    )
    
    best_model_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_best.pth')
    torch.save(best_state_overall, best_model_path)

    encoder_best, encoder_best_input_size = create_encoder_for_name(dataset_name, embedding_dim=args.embedding_dim, device=device, gem_p=args.gem_p)
    # HFEncoder creates `proj` lazily on first forward; initialize it before loading weights.
    _ensure_lazy_projection(encoder_best, encoder_best_input_size, device)
    encoder_best.load_state_dict(best_state_overall)
    prototype_memory_best = PrototypeMemory.from_state_dict(best_proto_state_overall, device=device)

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
    full_train_ds = train_split.get_subset(train_split.df['dataset'] == dataset_name)
    K_final, P_final = args.k, max(1, args.batch_size // args.k)
    final_loader = make_train_loader(
        full_train_ds,
        train_transform,
        p=P_final,
        k=K_final,
        num_workers=args.num_workers,
        identity_encoder=identity_encoder,
        seed=args.seed,
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers),
        prefetch_factor=int(args.prefetch_factor),
    )
    final_encoder, final_encoder_input_size = create_encoder_for_name(dataset_name, embedding_dim=args.embedding_dim, device='cpu', gem_p=args.gem_p)
    final_encoder.to(device)
    _ensure_lazy_projection(final_encoder, final_encoder_input_size, device)
    
    final_backbone = _extract_backbone_module(final_encoder)
    final_backbone_frozen = False
    if final_backbone is not None:
        _set_requires_grad(final_backbone, False)
        final_backbone_frozen = True
        
    final_optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, final_encoder.parameters()), 
        lr=best_lr if best_lr is not None else args.lr, 
        weight_decay=args.weight_decay
    )
    final_scaler = _make_grad_scaler(device)
    full_train_labels_for_proto = identity_encoder.encode_series(full_train_ds.metadata['identity'].fillna('').astype(str).tolist())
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
        final_encoder.train()
        total_loss = 0.0
        total_proto_nce = 0.0
        n_batches = 0
        for imgs, labels in final_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            final_optimizer.zero_grad()
            if final_scaler is not None:
                with _autocast_context(device):
                    emb = final_encoder(imgs)
                    prototype_memory_final.update(emb.detach(), labels)
                    loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory_final, temperature=args.temperature)
                    loss = loss_proto_nce
                final_scaler.scale(loss).backward()
                final_scaler.step(final_optimizer)
                final_scaler.update()
            else:
                emb = final_encoder(imgs)
                prototype_memory_final.update(emb.detach(), labels)
                loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory_final, temperature=args.temperature)
                loss = loss_proto_nce
                loss.backward()
                final_optimizer.step()
            total_loss += loss.item()
            total_proto_nce += float(loss_proto_nce.item())
            n_batches += 1
        if epoch % args.log_every == 0 or epoch == final_epochs:
            avg_loss = total_loss / max(1, n_batches)
            avg_proto_nce = total_proto_nce / max(1, n_batches)
            print(f'  final lr={best_lr if best_lr is not None else args.lr:.1e} epoch {epoch}/{final_epochs} loss={avg_loss:.4f} ProtoNCE={avg_proto_nce:.4f}')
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
    if reranker.is_enabled():
        exemplar_bank_full = build_identity_exemplar_bank(
            encoder=final_encoder,
            wl_dataset=full_train_ds,
            transform=eval_transform,
            identity_encoder=identity_encoder,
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

    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    test_like_size = min(len(test_ds), len(full_train_ds))
    if test_like_size > 0 and len(full_train_ds) > 0:
        rng = random.Random(42)
        sampled_indices = rng.sample(range(len(full_train_ds)), test_like_size)
        mask = np.zeros(len(full_train_ds), dtype=bool)
        mask[sampled_indices] = True
        sample_ds = full_train_ds.get_subset(mask)
        sample_ds.set_transform(None)
        # Identity labels are kept via WildlifeTorchDataset so ARI scoring stays valid.
        sample_torch = WildlifeTorchDataset(sample_ds, transform=eval_transform, identity_encoder=identity_encoder)
        sample_loader = DataLoader(
            sample_torch,
            batch_size=args.eval_batch_size,
            shuffle=False,
            worker_init_fn=_seed_worker if args.seed is not None else None,
            generator=(torch.Generator().manual_seed(int(args.seed)) if args.seed is not None else None),
            **_loader_runtime_kwargs(
                num_workers=args.num_workers,
                pin_memory=bool(args.pin_memory),
                persistent_workers=bool(args.persistent_workers),
                prefetch_factor=int(args.prefetch_factor),
            ),
        )
        best_eps_sample, best_score_sample, best_k_sample, best_tune_debug = tune_eps_from_validation(
            final_encoder,
            sample_loader,
            prototype_memory_final,
            eps_values,
            qe_k_candidates,
            device,
            alpha=args.qe_alpha,
            mask_ratio=0.2,  # Set 20% masking for final tuning as requested.
            reranker=reranker,
            exemplar_bank=exemplar_bank_full,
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
            rescue_max_cluster_size=int(args.rescue_max_cluster_size),
            rescue_proto_threshold=float(args.rescue_proto_threshold),
            rescue_proto_margin=float(args.rescue_proto_margin),
            rescue_consistency=float(args.rescue_consistency),
            prototype_first_route=bool(getattr(args, 'prototype_first_route', False)),
            prototype_first_threshold=float(getattr(args, 'prototype_first_threshold', 0.60)),
            prototype_first_margin=float(getattr(args, 'prototype_first_margin', 0.08)),
        )
        if best_eps_sample is not None:
            best_eps = best_eps_sample
            if best_k_sample is not None:
                best_k = best_k_sample
            print(f'  Test-like tuning ({test_like_size} samples) -> eps={best_eps:.3f}, k={best_k} (ARI={best_score_sample:.4f})')
            if best_tune_debug is not None:
                print(f'  Test-like Debug -> samples={test_like_size} | ARI={best_score_sample:.4f}')
                for line in _format_unified_debug_block('TestLike', best_tune_debug):
                    print(line)
                print(
                    f'  TestLike Masked -> subset_ari={float(best_tune_debug.get("masked_subset_ari", float("nan"))):.4f} '
                    f'| masked_anchor_attach={float(best_tune_debug.get("masked_anchor_attach_rate", float("nan"))):.4f}'
                )
        else:
            print(f'  Test-like tuning ({test_like_size} samples) failed; keeping eps={best_eps:.3f}, k={best_k}')
        del sample_loader
        del sample_torch
    else:
        print('  Skipping test-like tuning (no samples available or empty test split).')

    print(f'  Final submission eps={best_eps:.3f}, k={best_k if best_k is not None else 5}')
    generate_test_clusters(
        final_encoder,
        dataset_full,
        dataset_name,
        eval_transform,
        args,
        best_eps,
        k=best_k if best_k is not None else 5,
        alpha=args.qe_alpha,
        prototype_memory=prototype_memory_final,
        reranker=reranker,
        exemplar_bank=exemplar_bank_full,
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
        rescue_max_cluster_size=int(args.rescue_max_cluster_size),
        rescue_proto_threshold=float(args.rescue_proto_threshold),
        rescue_proto_margin=float(args.rescue_proto_margin),
        rescue_consistency=float(args.rescue_consistency),
        prototype_first_route=bool(getattr(args, 'prototype_first_route', False)),
        prototype_first_threshold=float(getattr(args, 'prototype_first_threshold', 0.60)),
        prototype_first_margin=float(getattr(args, 'prototype_first_margin', 0.08)),
    )
    encoder_best.cpu()
    del encoder_best
    del prototype_memory_best
    final_encoder.cpu()
    del final_encoder
    del prototype_memory_final
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
