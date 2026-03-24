import random
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset


class IdentityLabelEncoder:
    def __init__(self, identities: Sequence[str]):
        self.identity_to_label = {}
        self.label_to_identity = []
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
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(15),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    return T.Compose([
        T.Resize((input_size, input_size)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def split_train_val(ds, open_frac: float, seed: int = 42):
    """Split into train/val_known/val_unknown for lookup+discovery."""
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


class PKSampler(torch.utils.data.Sampler):
    """Sampler that ensures each batch contains P identities, and each identity has K samples."""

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
        random.shuffle(self.unique_labels)
        for i in range(0, len(self.unique_labels), self.p):
            p_labels = self.unique_labels[i:i + self.p]
            if len(p_labels) < self.p:
                p_labels = p_labels + random.sample(self.unique_labels, self.p - len(p_labels))

            batch_indices = []
            for lbl in p_labels:
                indices = self.label_to_indices[lbl]
                if len(indices) >= self.k:
                    batch_indices.extend(random.sample(indices, self.k))
                else:
                    batch_indices.extend(random.choices(indices, k=self.k))

            random.shuffle(batch_indices)
            yield from batch_indices

    def __len__(self):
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

__all__ = [
    'IdentityLabelEncoder',
    'WildlifeTorchDataset',
    'build_transform',
    'split_train_val',
    'extract_embeddings',
    'PKSampler',
    'make_train_loader',
    'make_loader',
]
