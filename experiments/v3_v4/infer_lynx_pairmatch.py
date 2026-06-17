from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from wildlife_datasets.datasets import AnimalCLEF2026

from lynx_pair_classifier_pipeline import _cluster_with_backend
from models.lynx_pairmatch_net import LynxPairMatchNet, orientation_to_id
from train_common_v3_new import build_record_image_preprocess, build_transform, seed_everything


DATASET_NAME = "LynxID2025"
CLUSTER_PREFIX = "cluster_LynxID2025_"
BEST_BASELINE_SUBMISSION = "./runs/candidates/lynx_louvainsplit_mid_excltop5/submission_lynx_louvainsplit_mid_excltop5.csv"


class RecordImageDataset(Dataset):
    def __init__(self, root: str, records: Sequence[Mapping[str, Any]], transform, image_preprocess) -> None:
        self.root = str(root)
        self.records = list(records)
        self.transform = transform
        self.image_preprocess = image_preprocess

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rec = self.records[int(index)]
        path = os.path.join(self.root, str(rec["path"]))
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.image_preprocess is not None:
                img = self.image_preprocess(img, rec)
            tensor = self.transform(img)
        return {
            "image": tensor,
            "orientation": orientation_to_id(str(rec.get("orientation", ""))),
            "image_id": str(rec["image_id"]),
        }


def _collate_images(batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "orientation": torch.tensor([item["orientation"] for item in batch], dtype=torch.long),
        "image_id": [str(item["image_id"]) for item in batch],
    }


@torch.no_grad()
def _extract_descriptors(
    model: LynxPairMatchNet,
    records: Sequence[Mapping[str, Any]],
    *,
    root: str,
    image_preprocess,
    transform,
    device: str,
    batch_size: int,
    num_workers: int,
) -> Tuple[np.ndarray, List[str], torch.Tensor, torch.Tensor]:
    loader = DataLoader(
        RecordImageDataset(root=root, records=records, transform=transform, image_preprocess=image_preprocess),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=True,
        collate_fn=_collate_images,
    )
    feats: List[np.ndarray] = []
    image_ids: List[str] = []
    image_cache: List[torch.Tensor] = []
    orientation_cache: List[torch.Tensor] = []
    model.eval()
    for batch in loader:
        images = batch["image"].to(device)
        orientation = batch["orientation"].to(device)
        desc = model.encode_images(images, orientation_ids=orientation)
        feats.append(desc.detach().cpu().numpy().astype(np.float32))
        image_ids.extend(batch["image_id"])
        image_cache.append(batch["image"].cpu())
        orientation_cache.append(batch["orientation"].cpu())
    if not feats:
        return (
            np.zeros((0, model.hidden_dim), dtype=np.float32),
            [],
            torch.zeros((0, 3, 1, 1), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.long),
        )
    out = np.concatenate(feats, axis=0)
    out /= np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)
    return (
        out.astype(np.float32),
        image_ids,
        torch.cat(image_cache, dim=0),
        torch.cat(orientation_cache, dim=0),
    )


@torch.no_grad()
def _score_pairs(
    model: LynxPairMatchNet,
    records: Sequence[Mapping[str, Any]],
    pairs: Sequence[Tuple[int, int]],
    *,
    image_cache: Optional[torch.Tensor],
    orientation_cache: Optional[torch.Tensor],
    root: str,
    image_preprocess,
    transform,
    device: str,
    batch_size: int,
) -> np.ndarray:
    scores = np.zeros((len(pairs),), dtype=np.float32)
    model.eval()
    for start in range(0, len(pairs), int(batch_size)):
        batch_pairs = pairs[start : start + int(batch_size)]
        if image_cache is not None and orientation_cache is not None:
            idx_a = [int(i) for i, _ in batch_pairs]
            idx_b = [int(j) for _, j in batch_pairs]
            image_a_t = image_cache[idx_a].to(device)
            image_b_t = image_cache[idx_b].to(device)
            ori_a_t = orientation_cache[idx_a].to(device)
            ori_b_t = orientation_cache[idx_b].to(device)
        else:
            image_a = []
            image_b = []
            ori_a = []
            ori_b = []
            for i, j in batch_pairs:
                rec_a = records[int(i)]
                rec_b = records[int(j)]
                path_a = os.path.join(root, str(rec_a["path"]))
                path_b = os.path.join(root, str(rec_b["path"]))
                with Image.open(path_a) as img_a:
                    img_a = img_a.convert("RGB")
                    if image_preprocess is not None:
                        img_a = image_preprocess(img_a, rec_a)
                    image_a.append(transform(img_a))
                with Image.open(path_b) as img_b:
                    img_b = img_b.convert("RGB")
                    if image_preprocess is not None:
                        img_b = image_preprocess(img_b, rec_b)
                    image_b.append(transform(img_b))
                ori_a.append(orientation_to_id(str(rec_a.get("orientation", ""))))
                ori_b.append(orientation_to_id(str(rec_b.get("orientation", ""))))
            image_a_t = torch.stack(image_a, dim=0).to(device)
            image_b_t = torch.stack(image_b, dim=0).to(device)
            ori_a_t = torch.tensor(ori_a, dtype=torch.long, device=device)
            ori_b_t = torch.tensor(ori_b, dtype=torch.long, device=device)
        out = model(
            image_a_t,
            image_b_t,
            orientation_a=ori_a_t,
            orientation_b=ori_b_t,
        )
        scores[start : start + len(batch_pairs)] = out["score"].detach().cpu().numpy().astype(np.float32)
    return scores


def _mutual_topk_pairs(scores: np.ndarray, topk: int, threshold: float) -> List[Tuple[int, int]]:
    if scores.shape[0] == 0:
        return []
    n = int(scores.shape[0])
    neigh = []
    for i in range(n):
        row = scores[i].copy()
        row[i] = -1.0
        order = np.argsort(row)[::-1]
        picked = [int(j) for j in order[: int(topk)] if float(row[j]) >= float(threshold)]
        neigh.append(set(picked))
    pairs: List[Tuple[int, int]] = []
    for i in range(n):
        for j in neigh[i]:
            if i < j and i in neigh[j]:
                pairs.append((int(i), int(j)))
    return pairs


def _connected_components_from_pairs(n: int, pairs: Sequence[Tuple[int, int]]) -> np.ndarray:
    parent = list(range(int(n)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in pairs:
        union(int(a), int(b))
    remap: Dict[int, int] = {}
    labels = np.zeros((int(n),), dtype=np.int32)
    for i in range(int(n)):
        root = find(i)
        if root not in remap:
            remap[root] = len(remap)
        labels[i] = remap[root]
    return labels.astype(int)


def _refine_large_clusters(labels: np.ndarray, score_matrix: np.ndarray, giant_min_size: int, threshold: float) -> np.ndarray:
    labels = np.asarray(labels, dtype=int).copy()
    next_label = int(np.max(labels)) + 1 if labels.size > 0 else 0
    for cid in sorted(set(labels.tolist())):
        member_idx = np.where(labels == int(cid))[0]
        if member_idx.size < int(giant_min_size):
            continue
        sub = np.asarray(score_matrix[np.ix_(member_idx, member_idx)], dtype=np.float32)
        refined = _cluster_with_backend(
            sub,
            backend="louvain_split_cc",
            threshold=float(threshold),
            core_threshold=min(0.99, float(threshold) + 0.10),
            min_seed_size=4,
        )
        uniq = sorted(set(refined.tolist()))
        if len(uniq) <= 1:
            continue
        first = True
        for sub_cid in uniq:
            sub_members = member_idx[np.where(refined == int(sub_cid))[0]]
            if first:
                labels[sub_members] = int(cid)
                first = False
            else:
                labels[sub_members] = int(next_label)
                next_label += 1
    remap: Dict[int, int] = {}
    out = np.zeros_like(labels, dtype=int)
    for idx, raw in enumerate(labels.tolist()):
        raw_i = int(raw)
        if raw_i not in remap:
            remap[raw_i] = len(remap)
        out[idx] = remap[raw_i]
    return out


def _merge_into_full_submission(
    *,
    baseline_submission: str,
    image_to_cluster: Mapping[str, str],
    output_path: str,
) -> None:
    with open(baseline_submission, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError(f"Empty baseline submission: {baseline_submission}")
    cluster_field = "cluster" if "cluster" in rows[0] else "cluster_id"
    for row in rows:
        image_id = str(row["image_id"])
        if image_id in image_to_cluster:
            row[cluster_field] = str(image_to_cluster[image_id])
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer Lynx PairMatchNet clusters on test split")
    parser.add_argument("--root", type=str, default="./animal-clef-2026")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="./runs/lynx_pairmatch_infer")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--topk-candidates", type=int, default=40)
    parser.add_argument("--graph-topk", type=int, default=6)
    parser.add_argument("--pair-threshold", type=float, default=0.55)
    parser.add_argument("--giant-min-size", type=int, default=48)
    parser.add_argument("--baseline-submission", type=str, default=BEST_BASELINE_SUBMISSION)
    parser.add_argument("--preserve-aspect-ratio", action="store_true")
    args = parser.parse_args()

    seed_everything(int(args.seed))
    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    input_size = int(ckpt.get("input_size", args.input_size)) if isinstance(ckpt, dict) else int(args.input_size)
    mean = tuple(float(x) for x in ckpt.get("mean", [0.485, 0.456, 0.406])) if isinstance(ckpt, dict) else (0.485, 0.456, 0.406)
    std = tuple(float(x) for x in ckpt.get("std", [0.229, 0.224, 0.225])) if isinstance(ckpt, dict) else (0.229, 0.224, 0.225)

    hidden_dim = int(ckpt.get("hidden_dim", 384)) if isinstance(ckpt, dict) else 384
    pair_hidden_dim = int(ckpt.get("pair_hidden_dim", 512)) if isinstance(ckpt, dict) else 512
    dropout = float(ckpt.get("dropout", 0.0)) if isinstance(ckpt, dict) else 0.0
    preserve_aspect_ratio = bool(ckpt.get("preserve_aspect_ratio", args.preserve_aspect_ratio)) if isinstance(ckpt, dict) else bool(args.preserve_aspect_ratio)

    model = LynxPairMatchNet(hidden_dim=hidden_dim, pair_hidden_dim=pair_hidden_dim, dropout=dropout).to(device)
    with torch.no_grad():
        dummy = torch.zeros((1, 3, int(input_size), int(input_size)), device=device)
        dummy_ori = torch.zeros((1,), dtype=torch.long, device=device)
        model(dummy, dummy, orientation_a=dummy_ori, orientation_b=dummy_ori)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    dataset_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    test_split = dataset_full.get_subset(dataset_full.df["split"] == "test")
    test_ds = test_split.get_subset(test_split.df["dataset"] == DATASET_NAME)
    test_records = [dict(row) for row in test_ds.metadata.to_dict("records")]
    image_preprocess = build_record_image_preprocess(DATASET_NAME, canonicalize_orientation=False, preserve_aspect_ratio=preserve_aspect_ratio)
    eval_transform = build_transform(
        input_size=int(input_size),
        is_training=False,
        mean=mean,
        std=std,
        preserve_aspect_ratio=preserve_aspect_ratio,
    )

    descs, image_ids, image_cache, orientation_cache = _extract_descriptors(
        model,
        test_records,
        root=args.root,
        image_preprocess=image_preprocess,
        transform=eval_transform,
        device=device,
        batch_size=int(args.eval_batch_size),
        num_workers=int(args.num_workers),
    )
    sim = np.asarray(descs, dtype=np.float32) @ np.asarray(descs, dtype=np.float32).T
    np.fill_diagonal(sim, -1.0)
    order = np.argsort(sim, axis=1)[:, ::-1]
    candidate_pairs: set[Tuple[int, int]] = set()
    for i in range(sim.shape[0]):
        for j in order[i, : int(args.topk_candidates)].tolist():
            if i == int(j):
                continue
            candidate_pairs.add((min(int(i), int(j)), max(int(i), int(j))))
    candidate_pairs_list = sorted(candidate_pairs)
    pair_scores = _score_pairs(
        model,
        test_records,
        candidate_pairs_list,
        image_cache=image_cache,
        orientation_cache=orientation_cache,
        root=args.root,
        image_preprocess=image_preprocess,
        transform=eval_transform,
        device=device,
        batch_size=int(args.pair_batch_size),
    )
    score_matrix = np.eye(sim.shape[0], dtype=np.float32)
    for (i, j), score in zip(candidate_pairs_list, pair_scores.tolist()):
        score_matrix[int(i), int(j)] = float(score)
        score_matrix[int(j), int(i)] = float(score)
    mutual_pairs = _mutual_topk_pairs(score_matrix, topk=int(args.graph_topk), threshold=float(args.pair_threshold))
    labels = _connected_components_from_pairs(score_matrix.shape[0], mutual_pairs)
    labels = _refine_large_clusters(labels, score_matrix, giant_min_size=int(args.giant_min_size), threshold=float(args.pair_threshold))

    image_to_cluster = {
        str(image_id): f"{CLUSTER_PREFIX}{int(label):04d}"
        for image_id, label in zip(image_ids, labels.tolist())
    }
    pure_path = os.path.join(args.out_dir, "submission_LynxID2025_pairmatch.csv")
    with open(pure_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id", "cluster"])
        writer.writeheader()
        for image_id in image_ids:
            writer.writerow({"image_id": str(image_id), "cluster": image_to_cluster[str(image_id)]})

    merged_path = os.path.join(args.out_dir, "submission_lynx_pairmatch_full.csv")
    _merge_into_full_submission(
        baseline_submission=str(args.baseline_submission),
        image_to_cluster=image_to_cluster,
        output_path=merged_path,
    )

    cluster_sizes = pd.Series(labels).value_counts().to_dict()
    summary = {
        "checkpoint": args.checkpoint,
        "pure_submission": pure_path,
        "full_submission": merged_path,
        "test_count": int(len(test_records)),
        "cluster_count": int(len(set(labels.tolist()))),
        "singleton_ratio": float(np.mean(pd.Series(labels).value_counts().to_numpy() == 1)),
        "largest_cluster_ratio": float(max(cluster_sizes.values()) / max(1, len(test_records))) if cluster_sizes else float("nan"),
        "candidate_pair_count": int(len(candidate_pairs_list)),
        "mutual_pair_count": int(len(mutual_pairs)),
    }
    with open(os.path.join(args.out_dir, "lynx_pairmatch_infer_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
