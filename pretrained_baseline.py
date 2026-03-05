import argparse
import os
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import timm
from sklearn.metrics import adjusted_rand_score
from torch.utils.data import DataLoader
from transformers import AutoModel
from wildlife_datasets.datasets import AnimalCLEF2026

from train_common import (
    WildlifeTorchDataset,
    build_transform,
    run_dbscan,
    supervised_nce_loss,
)

# nohup python -u pretrained_baseline.py > /data2/CL/AnimalCLEF/baseline-salamander.log 2>&1 &

MEGA_DATASETS = {'SalamanderID2025', 'SeaTurtleID2022'}
HF_DATASETS = {'LynxID2025', 'TexasHornedLizards'}


class MegaDescriptorExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = timm.create_model(
            'hf-hub:BVRA/MegaDescriptor-L-384', pretrained=True, num_classes=0, global_pool='avg'
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class MiewIDExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained('conservationxlabs/miewid-msv3', trust_remote_code=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(x)
        if isinstance(outputs, torch.Tensor):
            out = outputs
        elif hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            out = outputs.pooler_output
        elif hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
            out = outputs.last_hidden_state
        elif isinstance(outputs, (list, tuple)) and len(outputs) > 0:
            out = outputs[0]
        else:
            raise RuntimeError('Unexpected output from MiewID model')
        if out.dim() > 2:
            out = out.mean(dim=tuple(range(2, out.dim())))
        return out


def get_pretrained_extractor(dataset_name: str, device: str):
    if dataset_name in MEGA_DATASETS:
        extractor = MegaDescriptorExtractor()
        size = 384
    elif dataset_name in HF_DATASETS:
        extractor = MiewIDExtractor()
        size = 512
    else:
        raise ValueError(f'No pretrained extractor for dataset {dataset_name}')
    extractor.to(device)
    extractor.eval()
    return extractor, size


def extract_features(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    feats = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            emb = model(imgs)
            if emb.dim() > 2:
                emb = emb.mean(dim=tuple(range(2, emb.dim())))
            emb = F.normalize(emb, dim=1)
            feats.append(emb.cpu().numpy())
    if not feats:
        return np.zeros((0, 0), dtype=np.float32)
    return np.vstack(feats)


def parse_float_list(value: str) -> Sequence[float]:
    parts = [v.strip() for v in value.split(',') if v.strip()]
    parsed = []
    for p in parts:
        try:
            parsed.append(float(p))
        except ValueError:
            continue
    return parsed


def main():
    parser = argparse.ArgumentParser(description='Evaluate pretrained baseline and produce submission')
    parser.add_argument('--root', type=str, default='/data2/CL/AnimalCLEF/animal-clef-2026')
    parser.add_argument('--dataset', type=str, default='SalamanderID2025')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--eps-candidates', type=str, default='0.1,0.15,0.2,0.25,0.3,0.35,0.4，0.45,0.5')
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--out-dir', type=str, default='/data2/CL/pretrained_baseline')
    args = parser.parse_args()

    device = args.device if args.device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    dataset_full = AnimalCLEF2026(
        args.root,
        transform=None,
        load_label=True,
        factorize_label=True,
        check_files=False,
    )
    train_split = dataset_full.get_subset(dataset_full.df['split'] == 'train')
    train_ds = train_split.get_subset(train_split.df['dataset'] == args.dataset)
    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == args.dataset)

    if len(train_ds) == 0:
        raise RuntimeError(f'No training samples for {args.dataset}')
    if len(test_ds) == 0:
        raise RuntimeError(f'No test samples for {args.dataset}')

    extractor, size = get_pretrained_extractor(args.dataset, device)
    transform = build_transform(size)

    train_loader = DataLoader(
        WildlifeTorchDataset(train_ds, transform=transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        WildlifeTorchDataset(test_ds, transform=transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    train_feats = extract_features(extractor, train_loader, device)
    train_labels = np.array(WildlifeTorchDataset(train_ds).labels)
    if train_feats.size == 0:
        raise RuntimeError('No features extracted for training data')

    train_feats_t = torch.from_numpy(train_feats).to(device)
    train_labels_t = torch.from_numpy(train_labels).to(device)
    nce_loss = supervised_nce_loss(
        train_feats_t,
        train_labels_t,
        temperature=args.temperature,
        include_all_anchors=True,
    )
    print(f'Training set NCE loss (pretrained): {nce_loss.item():.6f}')

    eps_values = parse_float_list(args.eps_candidates)
    if not eps_values:
        raise ValueError('Please provide at least one eps candidate')

    sim = train_feats.dot(train_feats.T)
    best_eps = None
    best_score = -1.0
    for eps in eps_values:
        clusters = run_dbscan(sim, eps)
        score = adjusted_rand_score(train_labels, clusters)
        print(f'  eps={eps:.3f} -> ARI={score:.6f} clusters={len(np.unique(clusters))}')
        if best_eps is None or score > best_score:
            best_eps = float(eps)
            best_score = score
    print(f'Best eps={best_eps:.3f} with ARI={best_score:.6f} on training set')

    test_feats = extract_features(extractor, test_loader, device)
    if test_feats.size == 0:
        raise RuntimeError('No features extracted for test data')
    test_sim = test_feats.dot(test_feats.T)
    test_clusters = run_dbscan(test_sim, best_eps)

    submission = pd.DataFrame({
        'image_id': test_ds.metadata['image_id'],
        'cluster': [f'cluster_{args.dataset}_{int(lbl)}' for lbl in test_clusters],
    })
    fn = os.path.join(args.out_dir, f'submission_{args.dataset}.csv')
    submission.to_csv(fn, index=False)
    print(f'Saved pretrained submission -> {fn}')


if __name__ == '__main__':
    main()