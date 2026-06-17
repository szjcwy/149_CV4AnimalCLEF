import os
import gc
import argparse
import random
import contextlib
from typing import Dict, List, Sequence, Optional, Tuple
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
from warnings import filterwarnings
filterwarnings("ignore")

# Only apply backbone lr scaling on the MegaDescriptor (Salamander/SeaTurtle) datasets.
MEGADESCRIPTOR_DATASETS = {'SalamanderID2025', 'SeaTurtleID2022'}
FIXED_SEED = 42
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
    parser.add_argument('--root', type=str, default='./animal-clef-2026')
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
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--eps-candidates', type=str, default='')
    parser.add_argument('--save-submission', action='store_true')
    parser.add_argument('--backbone-freeze-epochs', type=int, default=5)
    # default to saving submission without requiring an explicit flag
    parser.set_defaults(save_submission=True)
    parser.add_argument('--out-dir', type=str, default='./runs/baseline')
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


def eps_to_similarity_threshold(eps: float) -> float:
    # Keep eps semantics from previous DBSCAN-like config and map to cosine-sim threshold.
    return float(np.clip(1.0 - float(eps), 0.0, 1.0))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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


def proto_nce_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototype_memory: PrototypeMemory,
    temperature: float,
) -> torch.Tensor:
    logits, proto_labels = prototype_memory.logits(features, temperature=temperature)
    label_to_col = {int(lbl): i for i, lbl in enumerate(proto_labels.tolist())}
    target_idx = [label_to_col.get(int(lbl), -1) for lbl in labels.tolist()]
    valid = torch.tensor([x >= 0 for x in target_idx], dtype=torch.bool, device=features.device)
    if not torch.any(valid):
        # Preserve graph shape while ignoring this batch when no matching prototype exists.
        return features.sum() * 0.0
    target = torch.tensor([x for x in target_idx if x >= 0], dtype=torch.long, device=features.device)
    return F.cross_entropy(logits[valid], target)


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
    """Refine features using Top-k nearest neighbors (Discovery Mode Query Expansion)."""
    if features.size == 0 or k <= 0:
        return features
    sim_matrix = np.dot(features, features.T)
    knn_indices = np.argsort(sim_matrix, axis=1)[:, -k:]
    expanded = np.zeros_like(features)
    for i in range(features.shape[0]):
        expanded[i] = features[i] + alpha * np.mean(features[knn_indices[i]], axis=0)
    # Normalization is essential for DBSCAN similarity/distance calculations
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
                      identity_encoder: Optional[IdentityLabelEncoder] = None):
    ds.set_transform(transform)
    torch_ds = WildlifeTorchDataset(ds, identity_encoder=identity_encoder)
    sampler = PKSampler(torch_ds.labels, p=p, k=k)
    generator = torch.Generator()
    generator.manual_seed(FIXED_SEED)
    return DataLoader(
        torch_ds,
        batch_size=p * k,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def make_loader(ds, transform: T.Compose, batch_size: int, shuffle: bool, num_workers: int,
                identity_encoder: Optional[IdentityLabelEncoder] = None, drop_last: bool = False):
    ds.set_transform(transform)
    generator = torch.Generator()
    generator.manual_seed(FIXED_SEED)
    return DataLoader(
        WildlifeTorchDataset(ds, identity_encoder=identity_encoder),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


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
    mask_ratio: float = 0.0,  # New: proportion of anchor IDs to mask for robust tuning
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
) -> None:
    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    if len(test_ds) == 0:
        print(f'  No test samples for {dataset_name}, skipping test clustering')
        return
    
    if prototype_memory is None:
        raise ValueError('generate_test_clusters requires prototype_memory in v2')
    proto, proto_labels = prototype_memory.normalized_prototypes()
    if proto.shape[0] == 0:
        print(f'  Warning: no initialized prototypes for {dataset_name}, all samples go discovery.')

    # 1. Extract Test Features
    loader = make_loader(test_ds, transform, args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    test_feats_raw = extract_embeddings(encoder, loader, args.device)
    test_feats_qe = query_expansion(test_feats_raw, k=k, alpha=alpha)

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
    cluster_labels_all = run_constrained_hclust(
        sim_all,
        threshold=eps_to_similarity_threshold(cluster_eps),
        anchor_ids=anchor_ids,
    )
    sample_cluster_labels = cluster_labels_all[n_proto:] if n_proto > 0 else cluster_labels_all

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

    print(
        f'  Unified constrained clustering: {len(test_ds)} samples -> '
        f'{len(unique_sample_clusters)} clusters (eps={cluster_eps:.3f}, qe_k={k}, qe_alpha={alpha})'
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
    seed_everything(FIXED_SEED)
    os.makedirs(args.out_dir, exist_ok=True)
    dataset_dir = os.path.join(args.out_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    args.dataset_dir = dataset_dir

    use_scaled_backbone_lr = dataset_name in MEGADESCRIPTOR_DATASETS
    print(f'Training {dataset_name} with device {device}')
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
            num_workers=args.num_workers,
            worker_init_fn=_seed_worker,
            generator=torch.Generator().manual_seed(FIXED_SEED),
        )
    if val_unknown_ds is not None and len(val_unknown_ds) > 0:
        val_unknown_ds.set_transform(None)
        val_unknown_torch = WildlifeTorchDataset(val_unknown_ds, transform=eval_transform, identity_encoder=identity_encoder)
        val_unknown_loader = DataLoader(
            val_unknown_torch,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            worker_init_fn=_seed_worker,
            generator=torch.Generator().manual_seed(FIXED_SEED),
        )
    if val_known_torch is not None and val_unknown_torch is not None:
        val_all_loader = DataLoader(
            ConcatDataset([val_known_torch, val_unknown_torch]),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            worker_init_fn=_seed_worker,
            generator=torch.Generator().manual_seed(FIXED_SEED),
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
                    val_gap, val_gap_per_eps = compute_unified_val_gap_multi(
                        encoder,
                        val_all_loader,
                        prototype_memory,
                        device,
                        cluster_eps_values=eval_eps_triplet,
                        qe_k=eval_qe_k,
                        qe_alpha=args.qe_alpha,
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

    # Re-train for the full configured number of epochs to match the user's training schedule.
    final_epochs = int(best_epoch_overall)
    full_train_ds = train_split.get_subset(train_split.df['dataset'] == dataset_name)
    K_final, P_final = args.k, max(1, args.batch_size // args.k)
    final_loader = make_train_loader(
        full_train_ds,
        train_transform,
        p=P_final,
        k=K_final,
        num_workers=args.num_workers,
        identity_encoder=identity_encoder,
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
    print(f'  Re-training on full train set for {final_epochs} epochs with lr={best_lr:.1e}')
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
            num_workers=args.num_workers,
            worker_init_fn=_seed_worker,
            generator=torch.Generator().manual_seed(FIXED_SEED),
        )
        best_eps_sample, best_score_sample, best_k_sample = tune_eps_from_validation(
            final_encoder,
            sample_loader,
            prototype_memory_final,
            eps_values,
            qe_k_candidates,
            device,
            alpha=args.qe_alpha,
            mask_ratio=0.2,  # Set 20% masking for final tuning as requested.
        )
        if best_eps_sample is not None:
            best_eps = best_eps_sample
            if best_k_sample is not None:
                best_k = best_k_sample
            print(f'  Test-like tuning ({test_like_size} samples) -> eps={best_eps:.3f}, k={best_k} (ARI={best_score_sample:.4f})')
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
