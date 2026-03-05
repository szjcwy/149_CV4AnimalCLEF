import os
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from torch.utils.data import DataLoader, Dataset
from wildlife_datasets.datasets import AnimalCLEF2026
from train_common import create_encoder_for_name, build_transform, query_expansion, relabel_negatives

# python -u analyze_orientation.py > /data2/CL/AnimalCLEF/analyze_lynx.log 2>&1 &
class SimpleTorchDataset(Dataset):
    def __init__(self, wl_dataset, transform=None):
        self.ds = wl_dataset
        self.transform = transform
        
    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, _ = self.ds[idx]
        if self.transform:
            img = self.transform(img)
        return img, idx

def extract_features(encoder, loader, device):
    encoder.eval()
    feats = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            emb = encoder(imgs)
            emb = F.normalize(emb, dim=1).cpu().numpy()
            feats.append(emb)
    return np.vstack(feats)

def run_dbscan(features, eps):
    sim = features.dot(features.T)
    max_val = np.max(sim) if sim.size > 0 else 1.0
    distance = (max_val - np.maximum(sim, 0)) / max_val
    clustering = DBSCAN(eps=eps, metric='precomputed', min_samples=2)
    labels = clustering.fit_predict(distance)
    return relabel_negatives(labels)

def analyze_bias(dataset_name, model_path, root='/data2/CL/AnimalCLEF/animal-clef-2026', device='cuda:0'):
    print(f"\n--- Bias Analysis for {dataset_name} ---")
    
    # 1. Load Data
    full_ds = AnimalCLEF2026(root, transform=None, load_label=True, factorize_label=True, check_files=False)
    # Analysis on Train split because orientation is most reliable there (or mixed split)
    ds = full_ds.get_subset(full_ds.df['dataset'] == dataset_name)
    metadata = ds.metadata.copy()
    
    # Check orientation distribution
    print("\n[Orientation Distribution]")
    print(metadata['orientation'].value_counts(dropna=False))
    
    # Filter valid orientations
    valid_mask = metadata['orientation'].notna() & (metadata['orientation'] != 'unknown')
    valid_ds = ds.get_subset(valid_mask)
    valid_metadata = valid_ds.metadata
    
    ids = valid_metadata['identity'].fillna('unknown_id')
    orientations = valid_metadata['orientation']
    
    print(f"\nSamples with valid orientation: {len(valid_ds)}")
    
    # 2. Extract Features
    input_size = 512 if dataset_name in ['LynxID2025', 'TexasHornedLizards'] else 384
    transform = build_transform(input_size)
    valid_ds.set_transform(transform)
    loader = DataLoader(SimpleTorchDataset(valid_ds), batch_size=64, shuffle=False, num_workers=4)
    
    encoder, _ = create_encoder_for_name(dataset_name, embedding_dim=256, device='cpu')
    state = torch.load(model_path, map_location='cpu')
    
    # Handle lazy projection initialization
    dummy = torch.zeros(1, 3, input_size, input_size)
    encoder(dummy)
    encoder.load_state_dict(state)
    encoder.to(device)
    
    feats = extract_features(encoder, loader, device)
    
    # 3. Analyze QE and Clustering
    k_list = [0,3,5,8]
    eps_list = [0.1,0.15, 0.2,0.25, 0.3,0.35, 0.4]
    
    results = []
    
    for k in k_list:
        feats_qe = query_expansion(feats, k=k, alpha=0.5)
        for eps in eps_list:
            clusters = run_dbscan(feats_qe, eps)
            
            # AMI vs Identity (Target)
            ami_id = adjusted_mutual_info_score(ids, clusters)
            # AMI vs Orientation (Bias)
            ami_ori = adjusted_mutual_info_score(orientations, clusters)
            
            # Cross-ARI (How much cluster maps to orientation)
            ari_ori = adjusted_rand_score(orientations, clusters)
            
            n_clusters = len(np.unique(clusters))
            results.append({
                'k': k, 'eps': eps, 
                'n_cls': n_clusters,
                'AMI_ID': ami_id, 
                'AMI_ORI': ami_ori,
                'Ratio_Bias': ami_ori / (ami_id + 1e-9)
            })
            
            print(f"QE k={k:2d}, eps={eps:.2f} -> Cls={n_clusters:4d} | AMI_ID: {ami_id:.4f} | AMI_ORI: {ami_ori:.4f} | BiasRatio: {ami_ori/(ami_id+1e-9):.2f}")

    # 4. Summary
    res_df = pd.DataFrame(results)
    best_row = res_df.loc[res_df['AMI_ID'].idxmax()]
    print("\n[Analysis Summary]")
    print(f"Highest Identity AMI: {best_row['AMI_ID']:.4f} (at k={best_row['k']}, eps={best_row['eps']})")
    print(f"Orientation (Bias) AMI at that point: {best_row['AMI_ORI']:.4f}")
    
    if best_row['Ratio_Bias'] > 0.8:
        print("!!! WARNING: High Bias detected. The model clusters are heavily dominated by ORIENTATION.")
    elif best_row['Ratio_Bias'] > 0.4:
        print("Warning: Moderate Bias. Orientation is a significant factor in clustering.")
    else:
        print("Good: Bias is low. Model appears to focus more on Identity than Orientation.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='LynxID2025', choices=['LynxID2025', 'TexasHornedLizards', 'SeaTurtleID2022', 'SalamanderID2025'])
    parser.add_argument('--model_path', type=str, default='/data2/CL/AnimalCLEF/experiment0223/LynxID2025/encoder_LynxID2025_fulltrain.pth')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()
    
    analyze_bias(args.dataset, args.model_path, device=args.device)
