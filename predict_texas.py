"""Minimal predictor for TexasHornedLizards.

Only: load TexasHornedLizards test subset, extract features with HF AutoModel,
compute similarity, sweep eps=np.linspace(0.001,0.5,11) and save submission
with official eps=0.24.
"""
# nohup python /data2/CL/AnimalCLEF/predict_texas.py > /data2/CL/AnimalCLEF/texas1.log 2>&1 &
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from transformers import AutoModel
from wildlife_datasets.datasets import AnimalCLEF2026
from sklearn.cluster import DBSCAN
import warnings
warnings.filterwarnings("ignore")


def relabel_negatives(labels):
    labels = np.array(labels)
    neg_indices = np.where(labels == -1)[0]
    if len(neg_indices) == 0:
        return labels
    new_labels = np.arange(labels.max() + 1, labels.max() + 1 + len(neg_indices))
    labels[neg_indices] = new_labels
    return labels


def run_DBSCAN(similarity, eps):
    # 使用 1 - similarity 作为距离，这样更直观
    distance = 1.0 - np.clip(similarity, 0, 1)
    # 如果还是合并，可以尝试平方来拉大差距：distance = (1.0 - similarity)**2
    clustering = DBSCAN(eps=eps, metric='precomputed', min_samples=2)
    clusters = clustering.fit(distance)
    return relabel_negatives(clusters.labels_)

def extract_hf_features(model, loader, device):
    model.eval()
    feats = []
    with torch.no_grad():
        for batch in loader:
            imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
            imgs = imgs.to(device)
            out = model(imgs)
            if isinstance(out, torch.Tensor):
                o = out
            elif hasattr(out, 'pooler_output') and getattr(out, 'pooler_output') is not None:
                o = out.pooler_output
            elif hasattr(out, 'last_hidden_state') and getattr(out, 'last_hidden_state') is not None:
                o = out.last_hidden_state
            elif isinstance(out, (list, tuple)) and len(out) > 0:
                o = out[0]
            else:
                raise RuntimeError('Unexpected HF model output')
            if o.dim() > 2:
                pool_dims = tuple(range(2, o.dim()))
                o = o.mean(dim=pool_dims)
            o = F.normalize(o, dim=1).cpu().numpy()
            feats.append(o)
    if len(feats) == 0:
        return np.zeros((0, 0))
    return np.vstack(feats)


def query_expansion(features, k=5, alpha=0.5):
    if k <= 0: return features
    sim_matrix = np.dot(features, features.T)
    knn_indices = np.argsort(sim_matrix, axis=1)[:, -k:]
    expanded = np.zeros_like(features)
    for i in range(features.shape[0]):
        expanded[i] = features[i] + alpha * np.mean(features[knn_indices[i]], axis=0)
    return expanded / (np.linalg.norm(expanded, axis=1, keepdims=True) + 1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default='/data2/CL/AnimalCLEF/animal-clef-2026')
    parser.add_argument('--out_dir', type=str, default='/data2/CL/AnimalCLEF')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--model_name', type=str, default='conservationxlabs/miewid-msv3')
    parser.add_argument('--input_size', type=int, default=512)
    parser.add_argument('--k', type=int, default=3, help='QE Top-k neighbors')
    parser.add_argument('--alpha', type=float, default=0.3, help='QE fusion alpha')
    args = parser.parse_args()

    device = args.device if args.device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    ds_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    ds_test = ds_full.get_subset(ds_full.df['split'] == 'test')
    texas_ds = ds_test.get_subset(ds_test.df['dataset'] == 'TexasHornedLizards')
    if len(texas_ds) == 0:
        print('No TexasHornedLizards entries in test split')
        return

    transform = T.Compose([T.Resize((args.input_size, args.input_size)), T.ToTensor(),
                           T.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))])
    texas_ds.set_transform(transform)
    loader = torch.utils.data.DataLoader(texas_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = AutoModel.from_pretrained(args.model_name, trust_remote_code=True)
    model.to(device)

    feats = extract_hf_features(model, loader, device)
    if feats.size == 0:
        print('No features extracted')
        return

    # Apply Query Expansion
    print(f'Applying Query Expansion with k={args.k}, alpha={args.alpha}...')
    feats = query_expansion(feats, k=args.k, alpha=args.alpha)
    sim = feats.dot(feats.T)
    print(f"Similarity Stats: Max={sim.max():.4f}, Min={sim.min():.4f}, Mean={sim.mean():.4f}")
    off_diag = sim[~np.eye(sim.shape[0], dtype=bool)]
    print(f"Off-diagonal Similarity: Mean={off_diag.mean():.4f}, Std={off_diag.std():.4f}")
    eps_candidates = np.linspace(0.001, 0.5, 11)
    print(f'eps sweep results (QE k={args.k}):')
    for eps in eps_candidates:
        cls = run_DBSCAN(sim, eps)
        print(f' eps={eps:.3f} -> clusters={len(np.unique(cls))}')

    # save official submission
    clusters = run_DBSCAN(sim, 0.18)
    out_df = pd.DataFrame({'image_id': texas_ds.metadata['image_id'],
                           'cluster': [f'cluster_TexasHornedLizards_{c}' for c in clusters]})
    out_df.to_csv(os.path.join(args.out_dir, 'submission_Texas.csv'), index=False)
    print(f"Saved submission to {os.path.join(args.out_dir, 'submission_Texas.csv')}")


if __name__ == '__main__':
    main()
