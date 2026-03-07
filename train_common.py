import os
import gc
import argparse
import random
from typing import List, Sequence, Optional, Tuple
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
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, f1_score
from warnings import filterwarnings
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
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr-grid', type=str, default='')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--embedding-dim', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--k', type=int, default=2, help='k for PKSampler')
    parser.add_argument('--lookup-threshold', type=float, default=0.9, help='Cosine similarity threshold for lookup vs discovery')
    parser.add_argument('--lookup-grid', type=str, default='', help='Grid of lookup thresholds to search')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--eps-candidates', type=str, default='')
    parser.add_argument('--official-eps', type=float, default=0.24)
    parser.add_argument('--save-submission', action='store_true')
    parser.add_argument('--backbone-freeze-epochs', type=int, default=5)
    # default to saving submission without requiring an explicit flag
    parser.set_defaults(save_submission=True)
    parser.add_argument('--out-dir', type=str, default='/data2/CL/AnimalCLEF/experiment0305')
    parser.add_argument('--log-every', type=int, default=5)
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--val-frac', type=float, default=0.15)
    parser.add_argument('--pool-size', type=int, default=0, help='Size of negative sample pool')
    parser.add_argument('--pool-sample-size', type=int, default=0, help='Number of negatives to sample from pool')
    # QE params
    parser.add_argument('--qe-k-candidates', type=str, default='3,5,10', help='QE neighbors tuning grid')
    parser.add_argument('--qe-alpha', type=float, default=0.5, help='QE fusion coefficient')
    parser.add_argument('--gem-p', type=float, default=3.0, help='GeM pooling power (1.0 = AvgPool, >1 = Focal Attention)')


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


class EmbeddingPool:
    def __init__(self, capacity: int, dim: int):
        self.capacity = capacity
        self.dim = dim
        self.features = np.zeros((capacity, dim), dtype=np.float32)
        self.labels = np.zeros((capacity,), dtype=int)
        self.ptr = 0
        self.size = 0

    def push(self, features: np.ndarray, labels: np.ndarray) -> None:
        if features.size == 0 or labels.size == 0:
            return
        n = len(features)
        if n > self.capacity:
            features = features[-self.capacity:]
            labels = labels[-self.capacity:]
            n = len(features)

        indices = np.arange(self.ptr, self.ptr + n) % self.capacity
        self.features[indices] = features
        self.labels[indices] = labels
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.size == 0:
            return np.zeros((0, self.dim), dtype=np.float32), np.zeros((0,), dtype=int)
        indices = np.random.choice(self.size, size=min(k, self.size), replace=False)
        return self.features[indices], self.labels[indices]


def supervised_nce_loss(features: torch.Tensor, labels: torch.Tensor, 
                        external_features: Optional[torch.Tensor] = None,
                        external_labels: Optional[torch.Tensor] = None,
                        temperature: float = 0.1, eps: float = 1e-8) -> torch.Tensor:
    features = F.normalize(features, dim=1)
    
    # 1. Internal Logits (Batch vs Batch) [B, B]
    sim_matrix = torch.matmul(features, features.t()) / temperature
    
    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.t()).float().to(features.device)
    
    # 2. External Logits (Batch vs Pool) [B, M]
    if external_features is not None:
        external_features = F.normalize(external_features, dim=1)
        sim_external = torch.matmul(features, external_features.t()) / temperature
        logits_full = torch.cat([sim_matrix, sim_external], dim=1)
        
        if external_labels is not None:
            ext_labels = external_labels.contiguous().view(1, -1)
            mask_external = torch.eq(labels, ext_labels).float().to(features.device)
        else:
            mask_external = torch.zeros_like(sim_external).to(features.device)
        mask_full = torch.cat([mask, mask_external], dim=1)
    else:
        logits_full = sim_matrix
        mask_full = mask
    # Stability trick: subtract max per row
    logits_max, _ = torch.max(logits_full, dim=1, keepdim=True)
    logits_full = logits_full - logits_max.detach()

    # Exp and Self-Contrast Masking
    logits_exp = torch.exp(logits_full)
    mask_self = torch.eye(features.shape[0], device=features.device)
    if external_features is not None:
        mask_self = torch.cat([mask_self, torch.zeros(features.shape[0], external_features.shape[0], device=features.device)], dim=1)
    
    logits_exp = logits_exp * (1 - mask_self)
    denom = logits_exp.sum(1, keepdim=True) + eps
    
    # Numerator: POSITIVE (non-self) targets
    mask_valid = mask_full * (1 - mask_self)
    numer = (logits_exp * mask_valid).sum(1) + eps
    
    # Standard Contrastive Loss: -log(P/A)
    # With PKSampler, every sample is guaranteed to have at least (K-1) positives in the batch
    loss = -torch.log(numer / denom.squeeze(1))
    
    return loss.mean()


def run_dbscan(similarity: np.ndarray, eps: float) -> np.ndarray:
    if similarity.size == 0:
        return np.zeros((0,), dtype=int)
    max_val = np.max(similarity)
    if max_val == 0:
        max_val = 1.0
    distance = (max_val - np.maximum(similarity, 0)) / max_val
    clustering = DBSCAN(eps=eps, metric='precomputed', min_samples=2)
    labels = clustering.fit_predict(distance)
    labels = relabel_negatives(labels)
    return labels


def relabel_negatives(labels: Sequence[int]) -> np.ndarray:
    labels = np.array(labels)
    neg_indices = np.where(labels == -1)[0]
    if len(neg_indices) == 0:
        return labels
    new_labels = np.arange(labels.max() + 1, labels.max() + 1 + len(neg_indices))
    labels[neg_indices] = new_labels
    return labels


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
    return DataLoader(
        torch_ds,
        batch_size=p * k,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=True,
    )


def make_loader(ds, transform: T.Compose, batch_size: int, shuffle: bool, num_workers: int,
                identity_encoder: Optional[IdentityLabelEncoder] = None, drop_last: bool = False):
    ds.set_transform(transform)
    return DataLoader(
        WildlifeTorchDataset(ds, identity_encoder=identity_encoder),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
    )


def compute_validation_metric(encoder: nn.Module, val_loader: Optional[DataLoader], device: str) -> Optional[float]:
    """Memory-efficient Similarity Separation Gap using chunking."""
    if val_loader is None:
        return None
    encoder.eval()
    all_feats = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            emb = encoder(imgs)
            emb = F.normalize(emb, dim=1)
            all_feats.append(emb.cpu())
            all_labels.append(labels.cpu())
    
    if not all_feats:
        return None
    
    feats = torch.cat(all_feats, dim=0)  # [N, D]
    labels = torch.cat(all_labels, dim=0)  # [N]
    N = feats.shape[0]
    
    pos_sim_sum = 0.0
    pos_sim_count = 0
    hard_neg_sum = 0.0
    hard_neg_count = 0
    
    # Process in chunks to avoid OOM for large N x N matrix
    chunk_size = 1024
    for i in range(0, N, chunk_size):
        end = min(i + chunk_size, N)
        chunk_feats = feats[i:end]  # [C, D]
        
        # Compute chunk vs all similarities
        sim_chunk = torch.mm(chunk_feats, feats.t())  # [C, N]
        
        chunk_labels = labels[i:end].view(-1, 1)  # [C, 1]
        all_labels_row = labels.view(1, -1)       # [1, N]
        
        # Positive Mask (same label, not self)
        mask_pos = (chunk_labels == all_labels_row)
        # Create a local self-mask for this chunk's position in the full matrix
        for row_idx in range(end - i):
            mask_pos[row_idx, i + row_idx] = False
            
        # Negative Mask (different labels)
        mask_neg = (chunk_labels != all_labels_row)
        
        # Accumulated Positives
        pos_vals = sim_chunk[mask_pos]
        pos_sim_sum += pos_vals.sum().item()
        pos_sim_count += pos_vals.numel()
        
        # Accumulated Hard Negatives (top-3 mean per sample)
        neg_only = sim_chunk.masked_fill(~mask_neg, float('-inf'))
        k_hard = min(3, neg_only.shape[1])
        topk_vals = torch.topk(neg_only, k=k_hard, dim=1).values
        hard_row = topk_vals.mean(dim=1)

        valid_negs = hard_row[torch.isfinite(hard_row)]
        hard_neg_sum += valid_negs.sum().item()
        hard_neg_count += valid_negs.numel()

    mean_pos = pos_sim_sum / (pos_sim_count + 1e-8)
    mean_hard_neg = hard_neg_sum / (hard_neg_count + 1e-8)
    
    return mean_pos - mean_hard_neg


def compute_lookup_results(
    encoder: nn.Module,
    train_loader: Optional[DataLoader],
    val_loader: Optional[DataLoader],
    device: str,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Returns (max_similarities, predicted_labels, ground_truth_labels) for lookup evaluation."""
    if train_loader is None or val_loader is None:
        return None
    encoder.eval()    
    # 1. Compute Centroids
    train_feats, train_labels = [], []
    with torch.no_grad():
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            emb = F.normalize(encoder(imgs), dim=1).cpu()
            train_feats.append(emb)
            train_labels.append(labels)
    
    train_feats = torch.cat(train_feats, dim=0)
    train_labels = torch.cat([l.cpu() if isinstance(l, torch.Tensor) else torch.tensor(l) for l in train_labels], dim=0)
    unique_labels = torch.unique(train_labels)

    centroids, centroid_labels = [], []
    for lbl in unique_labels:
        mask = (train_labels == lbl)
        c = train_feats[mask].mean(dim=0)
        centroids.append(c / (c.norm() + 1e-12))
        centroid_labels.append(lbl)
    centroids = torch.stack(centroids, dim=0)
    centroid_labels = torch.stack(centroid_labels)

    # 2. Evaluate on Val
    val_max_sims, val_preds, val_gt = [], [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            emb = F.normalize(encoder(imgs), dim=1).cpu()
            sims = torch.mm(emb, centroids.t())
            max_sim, idx = sims.max(dim=1)
            val_max_sims.append(max_sim)
            val_preds.append(centroid_labels[idx])
            val_gt.append(labels)
            
    return torch.cat(val_max_sims), torch.cat(val_preds), torch.cat(val_gt)


def compute_lookup_top1(
    encoder: nn.Module,
    train_loader: Optional[DataLoader],
    val_loader: Optional[DataLoader],
    device: str,
    threshold: float = 0.0
) -> Optional[float]:
    results = compute_lookup_results(encoder, train_loader, val_loader, device)
    if results is None:
        return None
    max_sims, preds, gts = results
    # Only count as correct if sim > threshold AND ID matches.
    accepted_mask = (max_sims > threshold)
    accepted_count = int(accepted_mask.sum().item())
    correct = (accepted_mask & (preds == gts)).sum().item()
    if accepted_count == 0:
        return 0.0
    return correct / float(accepted_count)


def tune_eps_from_validation(
    encoder: nn.Module,
    val_loader: Optional[DataLoader],
    val_labels: Optional[np.ndarray],
    eps_values: Sequence[float],
    k_candidates: Sequence[int],
    device: str,
    alpha: float = 0.5,
) -> Tuple[Optional[float], Optional[float], Optional[int]]:
    if val_loader is None or val_labels is None or len(val_labels) == 0:
        return None, None, None
    raw_feats = extract_embeddings(encoder, val_loader, device)
    if raw_feats.size == 0 or not k_candidates:
        return None, None, None
    
    best_eps: Optional[float] = None
    best_k: Optional[int] = None
    best_score: float = -1.0
    
    # Traversal Suggestion: Outer loop k, inner loop eps for efficient similarity re-computation
    for k in k_candidates:
        feats_qe = query_expansion(raw_feats, k=k, alpha=alpha)
        sim = feats_qe.dot(feats_qe.T)
        for eps in eps_values:
            clusters = run_dbscan(sim, eps)
            n_clusters = len(np.unique(clusters))
            score = adjusted_rand_score(val_labels, clusters)
            if best_eps is None or score > best_score:
                best_eps = float(eps)
                best_k = int(k)
                best_score = score
            # Show n_clusters and score for better tuning visibility
            print(f'      k={k:2d}, eps={eps:.3f} -> clusters={n_clusters:4d}, ARI={score:.6f}')
        print(f'   k={k:2d} -> best_ari={best_score:.6f} (at eps={best_eps:.3f})')
        
    return best_eps, best_score, best_k


def generate_test_clusters(
    encoder: nn.Module,
    dataset_full,
    dataset_name: str,
    transform: T.Compose,
    args,
    eps: float,
    k: int = 5,
    alpha: float = 0.5,
    train_loader: Optional[DataLoader] = None,
    lookup_threshold: float = 0.8  # 可根据验证集 Top-1 表现调整
) -> None:
    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    if len(test_ds) == 0:
        print(f'  No test samples for {dataset_name}, skipping test clustering')
        return
    
    # 1. Build Training Centroids (Gallery)
    print(f'  Building Training Centroids for Lookup...')
    encoder.eval()
    train_feats = []
    train_labels = []
    with torch.no_grad():
        for imgs, labels in train_loader:
            imgs = imgs.to(args.device)
            emb = F.normalize(encoder(imgs), dim=1).cpu()
            train_feats.append(emb)
            train_labels.append(labels)
    
    train_feats = torch.cat(train_feats, dim=0)
    train_labels = torch.cat(train_labels, dim=0)
    
    # IdentityLabelEncoder keeps the numeric IDs aligned with the shared metadata ordering.
    unique_labels = torch.unique(train_labels)
    centroids = []
    label_ids: List[int] = []
    
    # 从训练集中找回 labels 对应的原始 ID 字符串
    # 这里依赖前面创建的 IdentityLabelEncoder 保证标签顺序与 metadata 一致
    train_id_strings = train_loader.dataset.ds.metadata['identity'].fillna('').values
    train_labels_np = train_loader.dataset.labels
    
    for lbl in unique_labels:
        mask = (train_labels == lbl)
        c = train_feats[mask].mean(dim=0)
        centroids.append(c / (c.norm() + 1e-12))
        label_ids.append(int(lbl.item()))

    if not centroids:
        print(f"  Warning: No training centroids found for {dataset_name}. Skipping Stage 1.")
        centroids = torch.empty((0, train_feats.shape[1]))
    else:
        centroids = torch.stack(centroids, dim=0) # [NumIDs, Dim]

    # 2. Extract Test Features
    loader = make_loader(test_ds, transform, args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    test_feats_raw = extract_embeddings(encoder, loader, args.device)
    test_feats_t = torch.from_numpy(test_feats_raw).float()
    
    # 3. Two-Stage Inference
    final_labels = [None] * len(test_ds)
    
    # Stage 1: Lookup
    lookup_count = 0
    discovery_indices = list(range(len(test_ds)))
    
    if centroids.shape[0] > 0:
        sim_to_train = torch.mm(test_feats_t, centroids.t().to(test_feats_t.device)) # [NumTest, NumIDs]
        max_sims, best_id_idx = sim_to_train.max(dim=1)
        
        discovery_indices = []
        for i in range(len(test_ds)):
            if max_sims[i] > lookup_threshold:
                label_id = label_ids[best_id_idx[i]]
                final_labels[i] = f'cluster_{dataset_name}_{label_id}'
                lookup_count += 1
            else:
                discovery_indices.append(i)
        print(f'  Lookup phase: Matched {lookup_count}/{len(test_ds)} images to known IDs (T={lookup_threshold})')
    else:
        print(f'  Lookup phase: Skipped (No centroids)')
    
    # Stage 2: Discovery (DBSCAN)
    if discovery_indices:
        discovery_feats = test_feats_raw[discovery_indices]
        # 对未匹配样本进行 QE 加强
        discovery_feats_qe = query_expansion(discovery_feats, k=k, alpha=alpha)
        sim_discovery = discovery_feats_qe.dot(discovery_feats_qe.T)
        
        dbscan_labels = run_dbscan(sim_discovery, eps)
        offset_start = max(label_ids) + 1 if label_ids else 0
        new_label_map = {}
        next_new_id = offset_start
        for i, idx in enumerate(discovery_indices):
            label_value = dbscan_labels[i]
            if label_value not in new_label_map:
                new_label_map[label_value] = next_new_id
                next_new_id += 1
            final_labels[idx] = f'cluster_{dataset_name}_{new_label_map[label_value]}'
        print(f'  Discovery phase: Clustered {len(discovery_indices)} images into {len(np.unique(dbscan_labels))} new clusters')

    if args.save_submission:
        df = pd.DataFrame({
            'image_id': test_ds.metadata['image_id'].values, 
            'cluster': final_labels
        })
        fn = os.path.join(args.out_dir, f'submission_{dataset_name}_lookup_discovery.csv')
        df.to_csv(fn, index=False)
        print(f'   Saved hybrid submission to {fn}')


def run_dataset_training(args, dataset_name: str, input_size: int, lr_defaults: Sequence[float], eps_defaults: Sequence[float]) -> None:
    device = args.device if args.device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    args.device = device
    args.default_eps_candidates = list(eps_defaults)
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

    lookup_grid_values = parse_float_list(args.lookup_grid)
    if not lookup_grid_values:
        lookup_grid_values = [args.lookup_threshold]

    # Robustly parse eps candidates from args; accept string or iterable
    eps_values: List[float] = []
    if isinstance(args.eps_candidates, str):
        eps_values = parse_float_list(args.eps_candidates)
    elif isinstance(args.eps_candidates, (list, tuple)):
        try:
            eps_values = [float(x) for x in args.eps_candidates]
        except Exception:
            eps_values = []
    if not eps_values:
        eps_values = list(eps_defaults)
    args.eps_candidates = ','.join(str(v) for v in eps_values)

    train_transform = build_transform(input_size, is_training=True)
    eval_transform = build_transform(input_size, is_training=False)
    val_known_loader = None
    val_unknown_loader = None
    val_all_loader = None
    val_unknown_labels: Optional[np.ndarray] = None
    val_known_torch = None
    val_unknown_torch = None
    if val_known_ds is not None and len(val_known_ds) > 0:
        val_known_ds.set_transform(None)
        val_known_torch = WildlifeTorchDataset(val_known_ds, transform=eval_transform, identity_encoder=identity_encoder)
        val_known_loader = DataLoader(val_known_torch, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    if val_unknown_ds is not None and len(val_unknown_ds) > 0:
        val_unknown_ds.set_transform(None)
        val_unknown_torch = WildlifeTorchDataset(val_unknown_ds, transform=eval_transform, identity_encoder=identity_encoder)
        val_unknown_loader = DataLoader(val_unknown_torch, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
        val_unknown_labels = np.array(val_unknown_torch.labels)
    if val_known_torch is not None and val_unknown_torch is not None:
        val_all_loader = DataLoader(
            ConcatDataset([val_known_torch, val_unknown_torch]),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
    elif val_known_loader is not None:
        val_all_loader = val_known_loader
    elif val_unknown_loader is not None:
        val_all_loader = val_unknown_loader

    train_gallery_loader = None
    known_label_tensor = None
    if train_ds is not None and len(train_ds) > 0:
        train_gallery_mask = train_ds.metadata.index.isin(train_ds.metadata.index)
        train_gallery_ds = train_ds.get_subset(train_gallery_mask)
        train_gallery_ds.set_transform(None)
        train_gallery_torch = WildlifeTorchDataset(
            train_gallery_ds,
            transform=eval_transform,
            identity_encoder=identity_encoder,
        )
        train_gallery_loader = DataLoader(train_gallery_torch, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
        if train_gallery_torch.labels is not None and len(train_gallery_torch.labels) > 0:
            known_label_tensor = torch.from_numpy(np.array(train_gallery_torch.labels)).unique()

    best_lr: Optional[float] = None
    best_state_overall: Optional[dict] = None
    best_epoch_overall: Optional[int] = None
    
    # Track all evaluation results to pick Top-5 Top-1, then Best Gap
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
        scaler = amp.GradScaler(enabled=('cuda' in device and torch.cuda.is_available()))
        best_state_for_lr: Optional[dict] = None
        best_val_gap_for_lr = -1.0
        best_epoch_for_lr: int = 0
        lr_tag = str(lr).replace('.', 'p')
        per_lr_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_lr{lr_tag}.pth')

        pool = None
        if args.pool_size > 0:
            pool = EmbeddingPool(args.pool_size, args.embedding_dim)

        for epoch in range(1, args.epochs + 1):
            encoder.train()
            total_loss = 0.0
            n_batches = 0
            for imgs, labels in train_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                
                # Sample FROM pool (negatives)
                ext_feat_t, ext_lbl_t = None, None
                if pool is not None and pool.size > 0 and args.pool_sample_size > 0:
                    ef, el = pool.sample(args.pool_sample_size)
                    ext_feat_t = torch.from_numpy(ef).to(device)
                    ext_lbl_t = torch.from_numpy(el).to(device)

                if scaler is not None:
                    with amp.autocast(device_type='cuda'):
                        emb = encoder(imgs)
                        # Standard NCE loss with external negative pool
                        loss = supervised_nce_loss(emb, labels, external_features=ext_feat_t, external_labels=ext_lbl_t, temperature=args.temperature)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    emb = encoder(imgs)
                    loss = supervised_nce_loss(emb, labels, external_features=ext_feat_t, external_labels=ext_lbl_t, temperature=args.temperature)
                    loss.backward()
                    optimizer.step()
                
                # Push current batch TO pool
                if pool is not None:
                    # Normalize before pushing? 
                    # NCE random negatives usually work better if they are normalized unit vectors like the query.
                    # Our currnet NCE does F.normalize(external).
                    # So pushing raw or normalized doesn't matter for correctness, 
                    # but for precision/consistency we can push normalized. 
                    # Let's push raw as supervised_nce_loss handles normalization.
                    pool.push(emb.detach().float().cpu().numpy(), labels.cpu().numpy())

                total_loss += loss.item()
                n_batches += 1
            if epoch % args.log_every == 0 or epoch == args.epochs:
                avg_loss = total_loss / max(1, n_batches)
                print(f'  lr={lr:.1e} epoch {epoch}/{args.epochs} loss={avg_loss:.4f}')
                if (epoch % 5 == 0 or epoch == args.epochs):
                    val_gap = compute_validation_metric(encoder, val_unknown_loader, device)
                    lookup_results = compute_lookup_results(encoder, train_gallery_loader, val_all_loader, device)
                    
                    if val_gap is not None and lookup_results is not None:
                        max_sims, preds, gts = lookup_results
                        state_cpu = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
                        if known_label_tensor is not None:
                            is_known = torch.isin(gts, known_label_tensor)
                        else:
                            is_known = torch.ones_like(gts, dtype=torch.bool)
                        for t in lookup_grid_values:
                            # 1) Binary masks for overall Precision/Recall
                            accepted_np = (max_sims.cpu().numpy() > t)
                            y_true_np = gts.cpu().numpy()
                            y_pred_np = preds.cpu().numpy()
                            # actual_pos: samples belonging to training-known IDs (lookup targets)
                            actual_pos_mask = is_known.cpu().numpy()
                            
                            # 2) Statistics
                            tp_mask = accepted_np & (y_pred_np == y_true_np) & actual_pos_mask
                            tp = tp_mask.sum()
                            fp = (accepted_np & ~tp_mask).sum()
                            fn = (~accepted_np & actual_pos_mask).sum()
                            
                            val_prec = tp / (tp + fp + 1e-8)
                            val_recall = tp / (tp + fn + 1e-8)
                            val_f1 = 2 * val_prec * val_recall / (val_prec + val_recall + 1e-8)
                            
                            val_top1 = tp / (accepted_np.sum() + 1e-8) # Accuracy on accepted subset
                            accept_rate = accepted_np.mean()
                            
                            print(f'   Val Gap: {val_gap:.4f} | Prec: {val_prec:.4f} | Rec: {val_recall:.4f} | F1: {val_f1:.4f} | Acc: {val_top1:.4f} | AcceptRate: {accept_rate:.4f} | Epoch {epoch}')
                            
                            eval_records.append({
                                'lr': lr, 'epoch': epoch, 'lookup_threshold': t,
                                'gap': val_gap, 'top1': val_top1, 'f1': val_f1,
                                'prec': val_prec, 'recall': val_recall,
                                'accept_rate': accept_rate, 'state': state_cpu
                            })
                    elif val_gap is not None:
                        print(f'   Val Gap: {val_gap:.4f} at epoch {epoch}')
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
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not eval_records:
        print(f'No evaluation records found for {dataset_name}; skipping')
        return

    # 1. Filter by accept_rate > 5% to ensure stability and coverage
    filtered_records = [r for r in eval_records if r.get('accept_rate', 0.0) >= 0.05]
    if not filtered_records:
        print("   Warning: No evaluation records satisfy accept_rate >= 5%. Falling back to all records.")
        filtered_records = eval_records
    # 2. Selection Strategy: Take top N by F1 from filtered records
    n_candidates = 5 * max(1, len(lookup_grid_values))
    filtered_records.sort(key=lambda x: x['f1'], reverse=True)
    candidates = filtered_records[:n_candidates]
    
    # 3. Among these candidates, pick the one with best Val Gap (representation capability)
    candidates.sort(key=lambda x: x['gap'], reverse=True)
    best_record = candidates[0]
    
    best_lr = best_record['lr']
    best_epoch_overall = best_record['epoch']
    best_state_overall = best_record['state']
    best_lookup_threshold = best_record['lookup_threshold']
    
    print(f'  Selection Strategy: Filter (Accept > 5%) -> Top-{n_candidates} F1 -> Best Gap')
    best_record = candidates[0]
    
    # Simple assignment avoiding redundancy
    best_lr, best_epoch_overall = best_record['lr'], best_record['epoch']
    best_state_overall, best_lookup_threshold = best_record['state'], best_record['lookup_threshold']
    
    print(f'  Overall Best -> LR: {best_lr:.1e}, Epoch: {best_epoch_overall}, T: {best_lookup_threshold:.2f}, F1: {best_record["f1"]:.4f}, Prec: {best_record["prec"]:.4f}, Rec: {best_record["recall"]:.4f}, Gap: {best_record["gap"]:.4f}')
    
    best_model_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_best.pth')
    torch.save(best_state_overall, best_model_path)

    encoder_best, encoder_best_input_size = create_encoder_for_name(dataset_name, embedding_dim=args.embedding_dim, device=device, gem_p=args.gem_p)
    # HFEncoder creates `proj` lazily on first forward; initialize it before loading weights.
    _ensure_lazy_projection(encoder_best, encoder_best_input_size, device)
    encoder_best.load_state_dict(best_state_overall)

    best_eps, best_score, best_k = tune_eps_from_validation(
        encoder_best,
        val_unknown_loader,
        val_unknown_labels,
        eps_values,
        [int(x) for x in str(args.qe_k_candidates).split(',') if x.strip()] or [1],
        device,
        alpha=args.qe_alpha,
    )
    if best_eps is None:
        best_eps, best_k = args.official_eps, 5
        print(f'  Falling back to eps {best_eps:.3f}, k={best_k}')
    else:
        print(f'  Tuned eps={best_eps:.3f}, k={best_k} (ARI={best_score:.4f})')

    # Re-train for the full configured number of epochs to match the user's training schedule.
    # This avoids the heuristic 0.8 * best_epoch, which can under-train the final model.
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
    final_scaler = amp.GradScaler(enabled=('cuda' in device and torch.cuda.is_available()))
    final_pool = None
    if args.pool_size > 0:
        final_pool = EmbeddingPool(args.pool_size, args.embedding_dim)
    print(f'  Re-training on full train set for {final_epochs} epochs with lr={best_lr:.1e}')
    for epoch in range(1, final_epochs + 1):
        final_encoder.train()
        total_loss = 0.0
        n_batches = 0
        for imgs, labels in final_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            final_optimizer.zero_grad()
            ext_feat_t, ext_lbl_t = None, None
            if final_pool is not None and final_pool.size > 0 and args.pool_sample_size > 0:
                ef, el = final_pool.sample(args.pool_sample_size)
                ext_feat_t = torch.from_numpy(ef).to(device)
                ext_lbl_t = torch.from_numpy(el).to(device)
            if final_scaler is not None:
                with amp.autocast(device_type='cuda'):
                    emb = final_encoder(imgs)
                    loss = supervised_nce_loss(
                        emb,
                        labels,
                        external_features=ext_feat_t,
                        external_labels=ext_lbl_t, # Pool for negatives only
                        temperature=args.temperature,
                    )
                final_scaler.scale(loss).backward()
                final_scaler.step(final_optimizer)
                final_scaler.update()
            else:
                emb = final_encoder(imgs)
                loss = supervised_nce_loss(
                    emb,
                    labels,
                    external_features=ext_feat_t,
                    external_labels=None, # Pool for negatives only
                    temperature=args.temperature,
                )
                loss.backward()
                final_optimizer.step()
            if final_pool is not None:
                final_pool.push(emb.detach().float().cpu().numpy(), labels.cpu().numpy())
            total_loss += loss.item()
            n_batches += 1
        if epoch % args.log_every == 0 or epoch == final_epochs:
            avg_loss = total_loss / max(1, n_batches)
            print(f'  final lr={best_lr if best_lr is not None else args.lr:.1e} epoch {epoch}/{final_epochs} loss={avg_loss:.4f}')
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
    final_model_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_fulltrain.pth')
    torch.save(final_state_full, final_model_path)
    print(f'  Saved full-train encoder -> {final_model_path}')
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
        sample_loader = DataLoader(sample_torch, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
        sample_labels = np.array(sample_torch.labels)
        best_eps_sample, best_score_sample, best_k_sample = tune_eps_from_validation(
            final_encoder,
            sample_loader,
            sample_labels,
            eps_values,
            [int(x) for x in str(args.qe_k_candidates).split(',') if x.strip()] or [1],
            device,
            alpha=args.qe_alpha,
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
        train_loader=final_loader,
        lookup_threshold=best_lookup_threshold,
    )
    encoder_best.cpu()
    del encoder_best
    final_encoder.cpu()
    del final_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
