from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from wildlife_datasets.datasets import AnimalCLEF2026

from models.lynx_pairmatch_net import LynxPairMatchNet, orientation_to_id
from train_common_v3_new import (
    _extract_backbone_module,
    _resolve_last_stage_modules,
    _set_requires_grad,
    build_record_image_preprocess,
    build_transform,
    get_encoder_config_for_name,
    seed_everything,
)
from train_common_v4 import split_train_cluster_val


DATASET_NAME = "LynxID2025"
ARI_BASELINE_REFERENCE = 0.33196


def _records_from_dataset(ds) -> List[Dict[str, Any]]:
    return [dict(row) for row in ds.metadata.to_dict("records")]


def _orientation_group(rec: Mapping[str, Any]) -> str:
    ori = str(rec.get("orientation", "") or "").strip().lower()
    return ori if ori else "unknown"


def _load_image(root: str, rec: Mapping[str, Any], image_preprocess, transform) -> torch.Tensor:
    path = os.path.join(root, str(rec["path"]))
    with Image.open(path) as img:
        img = img.convert("RGB")
        if image_preprocess is not None:
            img = image_preprocess(img, rec)
        return transform(img)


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
) -> np.ndarray:
    feats: List[np.ndarray] = []
    model.eval()
    for start in range(0, len(records), int(batch_size)):
        batch_records = records[start : start + int(batch_size)]
        images = torch.stack([_load_image(root, rec, image_preprocess, transform) for rec in batch_records], dim=0).to(device)
        orientation_ids = torch.tensor([orientation_to_id(str(rec.get("orientation", ""))) for rec in batch_records], dtype=torch.long, device=device)
        desc = model.encode_images(images, orientation_ids=orientation_ids)
        feats.append(desc.detach().cpu().numpy().astype(np.float32))
    if not feats:
        return np.zeros((0, model.hidden_dim), dtype=np.float32)
    out = np.concatenate(feats, axis=0)
    out /= np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)
    return out.astype(np.float32)


def _build_hard_negative_map(records: Sequence[Mapping[str, Any]], descs: np.ndarray, topk: int) -> Dict[int, Dict[str, List[int]]]:
    if len(records) == 0:
        return {}
    sim = np.asarray(descs, dtype=np.float32) @ np.asarray(descs, dtype=np.float32).T
    np.fill_diagonal(sim, -1.0)
    order = np.argsort(sim, axis=1)[:, ::-1]
    out: Dict[int, Dict[str, List[int]]] = {}
    for i, rec in enumerate(records):
        label_i = str(rec.get("identity", ""))
        ori_i = _orientation_group(rec)
        same_side: List[int] = []
        cross_side: List[int] = []
        for j in order[i].tolist():
            if str(records[j].get("identity", "")) == label_i:
                continue
            ori_j = _orientation_group(records[j])
            if ori_i == ori_j:
                if len(same_side) < int(topk):
                    same_side.append(int(j))
            else:
                if len(cross_side) < int(topk):
                    cross_side.append(int(j))
            if len(same_side) >= int(topk) and len(cross_side) >= int(topk):
                break
        out[int(i)] = {"same_side": same_side, "cross_side": cross_side}
    return out


def _build_pair_pools(
    records: Sequence[Mapping[str, Any]],
    hard_negative_map: Optional[Mapping[int, Mapping[str, Sequence[int]]]] = None,
    max_positive_pairs_per_id: int = 64,
) -> Dict[str, List[Tuple[int, int]]]:
    label_to_idx: Dict[str, List[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        label_to_idx[str(rec.get("identity", ""))].append(int(idx))

    same_side_pos: List[Tuple[int, int]] = []
    cross_side_pos: List[Tuple[int, int]] = []
    rng = random.Random(123)
    for idxs in label_to_idx.values():
        local_pairs = []
        for i, a in enumerate(idxs):
            for b in idxs[i + 1 :]:
                local_pairs.append((int(a), int(b)))
        rng.shuffle(local_pairs)
        for a, b in local_pairs[: int(max_positive_pairs_per_id)]:
            if _orientation_group(records[a]) == _orientation_group(records[b]):
                same_side_pos.append((int(a), int(b)))
            else:
                cross_side_pos.append((int(a), int(b)))

    same_side_neg: List[Tuple[int, int]] = []
    cross_side_neg: List[Tuple[int, int]] = []
    seen_pairs = set()
    if hard_negative_map is not None:
        for i, item in hard_negative_map.items():
            for key, target in (("same_side", same_side_neg), ("cross_side", cross_side_neg)):
                for j in item.get(key, []):
                    pair = (min(int(i), int(j)), max(int(i), int(j)))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    target.append(pair)

    if not same_side_neg or not cross_side_neg:
        all_idx = list(range(len(records)))
        for i in all_idx:
            for j in all_idx[max(0, i + 1) : min(len(all_idx), i + 8)]:
                if str(records[i].get("identity", "")) == str(records[j].get("identity", "")):
                    continue
                target = same_side_neg if _orientation_group(records[i]) == _orientation_group(records[j]) else cross_side_neg
                target.append((int(i), int(j)))

    return {
        "same_side_positive": same_side_pos,
        "cross_side_positive": cross_side_pos,
        "same_side_negative": same_side_neg,
        "cross_side_negative": cross_side_neg,
    }


class BalancedPairDataset(Dataset):
    def __init__(
        self,
        *,
        root: str,
        records: Sequence[Mapping[str, Any]],
        pair_pools: Mapping[str, Sequence[Tuple[int, int]]],
        transform,
        image_preprocess,
        steps_per_epoch: int,
    ) -> None:
        self.root = str(root)
        self.records = list(records)
        self.transform = transform
        self.image_preprocess = image_preprocess
        self.steps_per_epoch = int(steps_per_epoch)
        self.pool_order = [
            "same_side_positive",
            "cross_side_positive",
            "same_side_negative",
            "cross_side_negative",
        ]
        self.pair_pools = {key: list(value) for key, value in pair_pools.items()}
        for key in self.pool_order:
            if not self.pair_pools.get(key):
                raise RuntimeError(f"Empty pair pool: {key}")

    def __len__(self) -> int:
        return int(self.steps_per_epoch)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        pool_name = self.pool_order[int(index) % len(self.pool_order)]
        pair = random.choice(self.pair_pools[pool_name])
        a, b = int(pair[0]), int(pair[1])
        rec_a = self.records[a]
        rec_b = self.records[b]
        label = 1.0 if "positive" in pool_name else 0.0
        return {
            "image_a": _load_image(self.root, rec_a, self.image_preprocess, self.transform),
            "image_b": _load_image(self.root, rec_b, self.image_preprocess, self.transform),
            "orientation_a": orientation_to_id(str(rec_a.get("orientation", ""))),
            "orientation_b": orientation_to_id(str(rec_b.get("orientation", ""))),
            "label": float(label),
        }


class FixedPairDataset(Dataset):
    def __init__(
        self,
        *,
        root: str,
        records: Sequence[Mapping[str, Any]],
        pairs: Sequence[Tuple[int, int, float]],
        transform,
        image_preprocess,
    ) -> None:
        self.root = str(root)
        self.records = list(records)
        self.pairs = list(pairs)
        self.transform = transform
        self.image_preprocess = image_preprocess

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        a, b, label = self.pairs[int(index)]
        rec_a = self.records[int(a)]
        rec_b = self.records[int(b)]
        return {
            "image_a": _load_image(self.root, rec_a, self.image_preprocess, self.transform),
            "image_b": _load_image(self.root, rec_b, self.image_preprocess, self.transform),
            "orientation_a": orientation_to_id(str(rec_a.get("orientation", ""))),
            "orientation_b": orientation_to_id(str(rec_b.get("orientation", ""))),
            "label": float(label),
        }


def _collate(batch: Sequence[Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
    return {
        "image_a": torch.stack([item["image_a"] for item in batch], dim=0),
        "image_b": torch.stack([item["image_b"] for item in batch], dim=0),
        "orientation_a": torch.tensor([item["orientation_a"] for item in batch], dtype=torch.long),
        "orientation_b": torch.tensor([item["orientation_b"] for item in batch], dtype=torch.long),
        "label": torch.tensor([item["label"] for item in batch], dtype=torch.float32),
    }


def _sample_fixed_eval_pairs(
    pair_pools: Mapping[str, Sequence[Tuple[int, int]]],
    *,
    max_per_bucket: int,
    seed: int,
) -> List[Tuple[int, int, float]]:
    rng = random.Random(int(seed))
    out: List[Tuple[int, int, float]] = []
    for key in ["same_side_positive", "cross_side_positive", "same_side_negative", "cross_side_negative"]:
        pairs = list(pair_pools.get(key, []))
        rng.shuffle(pairs)
        label = 1.0 if "positive" in key else 0.0
        out.extend([(int(a), int(b), float(label)) for a, b in pairs[: int(max_per_bucket)]])
    rng.shuffle(out)
    return out


def _ranking_loss(logits: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    pos = logits[labels > 0.5]
    neg = logits[labels <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_tensor(0.0)
    n = min(int(pos.numel()), int(neg.numel()))
    pos = pos[:n]
    neg = neg[:n]
    return F.relu(float(margin) - (pos - neg)).mean()


@torch.no_grad()
def evaluate_pairmatch(model: LynxPairMatchNet, loader: DataLoader, device: str) -> Dict[str, float]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    total_correct = 0.0
    total_count = 0
    for batch in loader:
        image_a = batch["image_a"].to(device)
        image_b = batch["image_b"].to(device)
        orientation_a = batch["orientation_a"].to(device)
        orientation_b = batch["orientation_b"].to(device)
        labels = batch["label"].to(device)
        out = model(image_a, image_b, orientation_a=orientation_a, orientation_b=orientation_b)
        logits = out["logits"]
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        total_correct += float((preds == labels).sum().item())
        total_count += int(labels.numel())
        all_logits.append(logits.detach().cpu().numpy().astype(np.float32))
        all_labels.append(labels.detach().cpu().numpy().astype(np.float32))
    logits_np = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0,), dtype=np.float32)
    labels_np = np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.float32)
    probs_np = 1.0 / (1.0 + np.exp(-logits_np))
    metrics = {
        "pair_accuracy": float(total_correct / max(1, total_count)),
        "pair_auroc": float(roc_auc_score(labels_np, probs_np)) if np.unique(labels_np).size >= 2 else float("nan"),
        "pair_ap": float(average_precision_score(labels_np, probs_np)) if np.unique(labels_np).size >= 2 else float("nan"),
        "pair_count": int(labels_np.size),
        "positive_ratio": float(np.mean(labels_np)) if labels_np.size > 0 else float("nan"),
    }
    return metrics


def _configure_unfreeze(model: LynxPairMatchNet, mode: str) -> None:
    backbone_module = _extract_backbone_module(model.backbone)
    if backbone_module is None:
        return
    mode = str(mode).strip().lower()
    if mode == "head_only":
        _set_requires_grad(backbone_module, False)
        return
    if mode == "last_stage":
        _set_requires_grad(backbone_module, False)
        for module in _resolve_last_stage_modules(backbone_module):
            if isinstance(module, (list, tuple)):
                for sub_module in module:
                    if isinstance(sub_module, nn.Module):
                        _set_requires_grad(sub_module, True)
            elif isinstance(module, nn.Module):
                _set_requires_grad(module, True)
        return
    _set_requires_grad(backbone_module, True)


def _save_run_config(run_dir: str, args: argparse.Namespace) -> None:
    payload = {key: value for key, value in vars(args).items() if isinstance(value, (str, int, float, bool, list))}
    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Lynx PairMatchNet v1")
    parser.add_argument("--root", type=str, default="./animal-clef-2026")
    parser.add_argument("--out-dir", type=str, default="./runs/lynx_pairmatch_v1")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--steps-per-epoch", type=int, default=2048)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=0.15)
    parser.add_argument("--ranking-margin", type=float, default=0.2)
    parser.add_argument("--symmetry-weight", type=float, default=0.10)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--pair-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--backbone-name", type=str, default="conservationxlabs/miewid-msv3")
    parser.add_argument("--backbone-unfreeze-mode", type=str, default="last_stage", choices=["head_only", "last_stage", "full_backbone"])
    parser.add_argument("--preserve-aspect-ratio", action="store_true")
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--val-cap-per-identity", type=int, default=32)
    parser.add_argument("--val-min-per-identity", type=int, default=12)
    parser.add_argument("--hard-negative-topk", type=int, default=12)
    parser.add_argument("--max-positive-pairs-per-id", type=int, default=64)
    parser.add_argument("--eval-pairs-per-bucket", type=int, default=1024)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    seed_everything(int(args.seed))
    device = args.device if torch.cuda.is_available() else "cpu"
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.out_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    _save_run_config(run_dir, args)

    dataset_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    train_split = dataset_full.get_subset(dataset_full.df["split"] == "train")
    lynx_ds = train_split.get_subset(train_split.df["dataset"] == DATASET_NAME)
    train_ds, val_ds, split_info = split_train_cluster_val(
        lynx_ds,
        val_frac=float(args.val_frac),
        seed=int(args.seed),
        cap_per_identity=int(args.val_cap_per_identity),
        min_per_identity=int(args.val_min_per_identity),
    )
    if val_ds is None:
        raise RuntimeError("split_train_cluster_val returned no validation split for Lynx")

    model_input_size, preprocess_cfg = get_encoder_config_for_name(DATASET_NAME, backbone_variant="auto")
    input_size = int(args.input_size or model_input_size or 384)
    mean = tuple(float(x) for x in preprocess_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in preprocess_cfg.get("std", (0.229, 0.224, 0.225)))
    image_preprocess = build_record_image_preprocess(DATASET_NAME, canonicalize_orientation=False, preserve_aspect_ratio=bool(args.preserve_aspect_ratio))
    train_transform = build_transform(
        input_size=input_size,
        is_training=True,
        mean=mean,
        std=std,
        preserve_aspect_ratio=bool(args.preserve_aspect_ratio),
        hflip_prob=0.0,
        random_erasing_prob=0.10,
        random_rotation_degrees=5.0,
        grayscale_prob=0.10,
        blur_prob=0.10,
        downsample_prob=0.10,
        jpeg_prob=0.10,
        train_crop_scale_min=0.92,
        train_crop_scale_max=1.0,
    )
    eval_transform = build_transform(
        input_size=input_size,
        is_training=False,
        mean=mean,
        std=std,
        preserve_aspect_ratio=bool(args.preserve_aspect_ratio),
    )

    train_records = _records_from_dataset(train_ds)
    val_records = _records_from_dataset(val_ds)

    model = LynxPairMatchNet(
        backbone_name=str(args.backbone_name),
        hidden_dim=int(args.hidden_dim),
        pair_hidden_dim=int(args.pair_hidden_dim),
        dropout=float(args.dropout),
    ).to(device)
    _configure_unfreeze(model, "head_only")

    train_hard = None
    val_hard = None
    if int(args.hard_negative_topk) > 0:
        print("[lynx_pairmatch] mining initial hard negatives...")
        init_train_desc = _extract_descriptors(
            model,
            train_records,
            root=args.root,
            image_preprocess=image_preprocess,
            transform=eval_transform,
            device=device,
            batch_size=int(args.eval_batch_size),
        )
        init_val_desc = _extract_descriptors(
            model,
            val_records,
            root=args.root,
            image_preprocess=image_preprocess,
            transform=eval_transform,
            device=device,
            batch_size=int(args.eval_batch_size),
        )
        train_hard = _build_hard_negative_map(train_records, init_train_desc, topk=int(args.hard_negative_topk))
        val_hard = _build_hard_negative_map(val_records, init_val_desc, topk=max(8, int(args.hard_negative_topk)))
    train_pair_pools = _build_pair_pools(train_records, train_hard, max_positive_pairs_per_id=int(args.max_positive_pairs_per_id))
    val_pair_pools = _build_pair_pools(val_records, val_hard, max_positive_pairs_per_id=max(16, int(args.max_positive_pairs_per_id // 2)))

    train_loader = DataLoader(
        BalancedPairDataset(
            root=args.root,
            records=train_records,
            pair_pools=train_pair_pools,
            transform=train_transform,
            image_preprocess=image_preprocess,
            steps_per_epoch=int(args.steps_per_epoch),
        ),
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        collate_fn=_collate,
    )
    val_loader = DataLoader(
        FixedPairDataset(
            root=args.root,
            records=val_records,
            pairs=_sample_fixed_eval_pairs(val_pair_pools, max_per_bucket=int(args.eval_pairs_per_bucket), seed=int(args.seed)),
            transform=eval_transform,
            image_preprocess=image_preprocess,
        ),
        batch_size=int(args.eval_batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        collate_fn=_collate,
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.startswith("cuda")))
    bce_loss = torch.nn.BCEWithLogitsLoss()
    best_metric = -1.0
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    for epoch in range(1, int(args.epochs) + 1):
        if epoch == int(args.warmup_epochs) + 1:
            _configure_unfreeze(model, str(args.backbone_unfreeze_mode))
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(args.lr), weight_decay=float(args.weight_decay))
        model.train()
        loss_meter = 0.0
        steps = 0
        for batch in train_loader:
            image_a = batch["image_a"].to(device, non_blocking=True)
            image_b = batch["image_b"].to(device, non_blocking=True)
            orientation_a = batch["orientation_a"].to(device, non_blocking=True)
            orientation_b = batch["orientation_b"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(args.amp and device.startswith("cuda"))):
                out = model(image_a, image_b, orientation_a=orientation_a, orientation_b=orientation_b)
                logits = out["logits"]
                loss = bce_loss(logits, labels)
                if float(args.ranking_weight) > 0.0:
                    loss = loss + float(args.ranking_weight) * _ranking_loss(logits, labels, margin=float(args.ranking_margin))
                if float(args.symmetry_weight) > 0.0:
                    out_ba = model(image_b, image_a, orientation_a=orientation_b, orientation_b=orientation_a)
                    loss = loss + float(args.symmetry_weight) * F.mse_loss(logits, out_ba["logits"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_meter += float(loss.item())
            steps += 1
        val_metrics = evaluate_pairmatch(model, val_loader, device=device)
        epoch_row = {
            "epoch": int(epoch),
            "train_loss": float(loss_meter / max(1, steps)),
            **val_metrics,
        }
        history.append(epoch_row)
        print(json.dumps(epoch_row, ensure_ascii=False))
        current_metric = float(val_metrics.get("pair_auroc", float("nan")))
        if np.isfinite(current_metric) and current_metric > best_metric:
            best_metric = current_metric
            best_metrics = dict(epoch_row)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "best_metrics": best_metrics,
                    "split_info": split_info,
                    "input_size": int(input_size),
                    "mean": list(mean),
                    "std": list(std),
                    "hidden_dim": int(args.hidden_dim),
                    "pair_hidden_dim": int(args.pair_hidden_dim),
                    "dropout": float(args.dropout),
                    "preserve_aspect_ratio": bool(args.preserve_aspect_ratio),
                },
                os.path.join(run_dir, "lynx_pairmatch_best.pth"),
            )

    history_path = os.path.join(run_dir, "lynx_pairmatch_history.csv")
    pd.DataFrame(history).to_csv(history_path, index=False)
    summary = {
        "run_dir": run_dir,
        "dataset": DATASET_NAME,
        "ari_pair_classifier_reference": float(ARI_BASELINE_REFERENCE),
        "best_metrics": best_metrics,
        "split_info": split_info,
        "train_pair_pool_sizes": {key: int(len(value)) for key, value in train_pair_pools.items()},
        "val_pair_pool_sizes": {key: int(len(value)) for key, value in val_pair_pools.items()},
        "history_csv": history_path,
    }
    with open(os.path.join(run_dir, "lynx_pairmatch_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
