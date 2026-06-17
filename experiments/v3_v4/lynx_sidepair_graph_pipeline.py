"""Lynx side-aware pair graph pipeline.

This pipeline trains an image-pair classifier end-to-end on top of orientation-routed
Lynx towers, then optimizes the pair graph with iterative split/merge refinement.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lynx_pair_classifier_pipeline import (
    _connected_components_from_adjacency,
    _load_encoder_from_run,
    _normalize_rows,
    _summarize_clusters,
    _topk_neighbors,
    _write_submission,
)
from train_common_v3_new import (
    IdentityLabelEncoder,
    WildlifeTorchDataset,
    adjusted_rand_score,
    build_record_image_preprocess,
    seed_everything,
)
from train_common_v4 import (
    _build_runtime_transform,
    _cluster_from_similarity,
    _extract_dataset_embeddings_with_debug,
    add_common_args,
    split_train_cluster_val,
)
from wildlife_datasets.datasets import AnimalCLEF2026


DEFAULT_INIT_RUN = "runs/lynx_v4_partaware_full_20260423/20260423_224831"
DEFAULT_TARGET_CLUSTER_COUNT = 358
DEFAULT_TARGET_SINGLETON_RATIO = 0.7122905027932961
DEFAULT_TARGET_LARGEST_RATIO = 0.10465116279069768


def _log(msg: str) -> None:
    print(msg, flush=True)


def _selection_score(
    *,
    ari_all: float,
    cluster_count: float,
    singleton_ratio: float,
    largest_ratio: float,
    target_cluster_count: float,
    target_singleton_ratio: float,
    target_largest_ratio: float,
    weight_cluster_count: float,
    weight_singleton_ratio: float,
    weight_largest_ratio: float,
) -> float:
    cluster_pen = abs(float(cluster_count) - float(target_cluster_count)) / max(1.0, float(target_cluster_count))
    singleton_pen = abs(float(singleton_ratio) - float(target_singleton_ratio))
    largest_pen = abs(float(largest_ratio) - float(target_largest_ratio))
    return float(ari_all) - (
        float(weight_cluster_count) * cluster_pen
        + float(weight_singleton_ratio) * singleton_pen
        + float(weight_largest_ratio) * largest_pen
    )


def _norm_orientation(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text == "left":
        return "left"
    if text == "right":
        return "right"
    return "other"


class _LynxImageDataset(Dataset):
    def __init__(self, wl_dataset, *, transform, image_preprocess, identity_encoder: IdentityLabelEncoder):
        self.ds = wl_dataset
        self.transform = transform
        self.image_preprocess = image_preprocess
        self.records = wl_dataset.metadata.reset_index(drop=True).to_dict("records")
        ids = wl_dataset.metadata["identity"].fillna("").astype(str).tolist()
        self.labels = identity_encoder.encode_series(ids)
        self.orientations = [_norm_orientation(rec.get("orientation", "")) for rec in self.records]

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        sample = self.ds[int(idx)]
        img = sample[0] if isinstance(sample, (tuple, list)) else sample
        rec = self.records[int(idx)]
        if self.image_preprocess is not None:
            img = self.image_preprocess(img, rec)
        img_t = self.transform(img) if self.transform is not None else img
        return img_t, int(self.labels[int(idx)]), str(self.orientations[int(idx)]), int(idx)


class _PairDataset(Dataset):
    def __init__(self, image_ds: _LynxImageDataset, pairs: Sequence[Tuple[int, int]], labels: Sequence[int], weights: Sequence[float]):
        self.image_ds = image_ds
        self.pairs = [(int(a), int(b)) for a, b in pairs]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.weights = np.asarray(weights, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        a, b = self.pairs[int(idx)]
        img_a, _, ori_a, _ = self.image_ds[a]
        img_b, _, ori_b, _ = self.image_ds[b]
        return img_a, img_b, float(self.labels[int(idx)]), float(self.weights[int(idx)]), str(ori_a), str(ori_b)


class _EmbeddingPairDataset(Dataset):
    def __init__(
        self,
        embeddings: np.ndarray,
        orientations: Sequence[str],
        pairs: Sequence[Tuple[int, int]],
        labels: Sequence[float],
        weights: Sequence[float],
    ):
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.orientations = [str(x) for x in orientations]
        self.pairs = [(int(a), int(b)) for a, b in pairs]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.weights = np.asarray(weights, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        a, b = self.pairs[int(idx)]
        return (
            self.embeddings[a],
            self.embeddings[b],
            float(self.labels[int(idx)]),
            float(self.weights[int(idx)]),
            str(self.orientations[a]),
            str(self.orientations[b]),
        )


class LynxSideAwarePairModel(nn.Module):
    def __init__(self, base_encoder: nn.Module, embedding_dim: int = 512):
        super().__init__()
        self.left_tower = copy.deepcopy(base_encoder)
        self.right_tower = copy.deepcopy(base_encoder)
        self.texture_boost = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.crop_blend_left = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self.crop_blend_right = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self.crop_blend_other = nn.Parameter(torch.tensor(0.40, dtype=torch.float32))
        self.embed_scale_left = nn.Parameter(torch.zeros((1, int(embedding_dim)), dtype=torch.float32))
        self.embed_scale_right = nn.Parameter(torch.zeros((1, int(embedding_dim)), dtype=torch.float32))
        self.embed_scale_other = nn.Parameter(torch.zeros((1, int(embedding_dim)), dtype=torch.float32))
        self.embed_bias_left = nn.Parameter(torch.zeros((1, int(embedding_dim)), dtype=torch.float32))
        self.embed_bias_right = nn.Parameter(torch.zeros((1, int(embedding_dim)), dtype=torch.float32))
        self.embed_bias_other = nn.Parameter(torch.zeros((1, int(embedding_dim)), dtype=torch.float32))
        feat_dim = int(embedding_dim) * 4
        self.same_head = nn.Sequential(
            nn.Linear(feat_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.10),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
        )
        self.cross_head = nn.Sequential(
            nn.Linear(feat_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.10),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
        )
        self.other_head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.10),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _tower_norm_stats(tower: nn.Module, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = getattr(tower, "_norm_mean", None)
        std = getattr(tower, "_norm_std", None)
        if not isinstance(mean, torch.Tensor) or not isinstance(std, torch.Tensor):
            mean = torch.tensor((0.485, 0.456, 0.406), dtype=dtype, device=device).view(1, 3, 1, 1)
            std = torch.tensor((0.229, 0.224, 0.225), dtype=dtype, device=device).view(1, 3, 1, 1)
        else:
            mean = mean.to(device=device, dtype=dtype)
            std = std.to(device=device, dtype=dtype)
        return mean, std

    def _recover_rgb(self, x: torch.Tensor, tower: nn.Module) -> torch.Tensor:
        mean, std = self._tower_norm_stats(tower, x.device, x.dtype)
        return torch.clamp(x * std + mean, 0.0, 1.0)

    @staticmethod
    def _foreground_mask(rgb: torch.Tensor) -> torch.Tensor:
        luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        max_rgb = rgb.amax(dim=1, keepdim=True)
        fg = torch.where((max_rgb > 0.06) | (luma > 0.04), 1.0, 0.0).to(rgb.dtype)
        return F.avg_pool2d(fg, kernel_size=9, stride=1, padding=4).clamp(0.0, 1.0)

    def _interior_focus(self, rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fg = self._foreground_mask(rgb)
        local_mean = F.avg_pool2d(rgb, kernel_size=7, stride=1, padding=3)
        texture = (rgb - local_mean).abs().mean(dim=1, keepdim=True)
        texture = texture / texture.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        yy = torch.linspace(-1.0, 1.0, rgb.shape[-2], device=rgb.device, dtype=rgb.dtype).view(1, 1, -1, 1)
        xx = torch.linspace(-1.0, 1.0, rgb.shape[-1], device=rgb.device, dtype=rgb.dtype).view(1, 1, 1, -1)
        center_prior = torch.exp(-((xx / 0.92) ** 2 + (yy / 0.66) ** 2))
        edge = (fg - F.avg_pool2d(fg, kernel_size=5, stride=1, padding=2)).abs().clamp(0.0, 1.0)
        interior = fg * (0.55 * center_prior + 0.45 * texture)
        focus = interior * (1.0 - 0.30 * edge)
        focus = F.avg_pool2d(focus, kernel_size=5, stride=1, padding=2)
        focus = focus / focus.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return focus.clamp(0.0, 1.0), fg

    @staticmethod
    def _interior_crop(rgb: torch.Tensor, focus: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[0] <= 0:
            return rgb
        out: List[torch.Tensor] = []
        target_h = int(rgb.shape[-2])
        target_w = int(rgb.shape[-1])
        crop_mask = ((0.65 * focus + 0.35 * fg)[:, 0] > 0.20)
        for idx in range(int(rgb.shape[0])):
            coords = torch.nonzero(crop_mask[idx], as_tuple=False)
            if coords.numel() <= 0:
                out.append(rgb[idx : idx + 1])
                continue
            y0 = int(coords[:, 0].min().item())
            y1 = int(coords[:, 0].max().item()) + 1
            x0 = int(coords[:, 1].min().item())
            x1 = int(coords[:, 1].max().item()) + 1
            box_h = max(1, y1 - y0)
            box_w = max(1, x1 - x0)
            pad_y = max(4, int(round(0.06 * box_h)))
            pad_x = max(4, int(round(0.08 * box_w)))
            y0 = max(0, y0 - pad_y)
            y1 = min(target_h, y1 + pad_y)
            x0 = max(0, x0 - pad_x)
            x1 = min(target_w, x1 + pad_x)
            crop = rgb[idx : idx + 1, :, y0:y1, x0:x1]
            out.append(F.interpolate(crop, size=(target_h, target_w), mode="bilinear", align_corners=False))
        return torch.cat(out, dim=0)

    def _prepare_tower_input(self, imgs: torch.Tensor, orientations: Sequence[str], tower: nn.Module) -> torch.Tensor:
        rgb = self._recover_rgb(imgs, tower)
        focus, fg = self._interior_focus(rgb)
        crop = self._interior_crop(rgb, focus, fg)
        boost = torch.clamp(self.texture_boost, min=0.0, max=1.0).to(device=imgs.device, dtype=imgs.dtype)
        mean, std = self._tower_norm_stats(tower, imgs.device, imgs.dtype)
        mixed_rgb = []
        for idx, ori in enumerate(orientations):
            norm_ori = _norm_orientation(ori)
            if norm_ori == "left":
                blend = torch.clamp(self.crop_blend_left, min=0.0, max=0.95)
            elif norm_ori == "right":
                blend = torch.clamp(self.crop_blend_right, min=0.0, max=0.95)
            else:
                blend = torch.clamp(self.crop_blend_other, min=0.0, max=0.95)
            blend = blend.to(device=imgs.device, dtype=imgs.dtype)
            focus_i = focus[idx : idx + 1]
            fg_i = fg[idx : idx + 1]
            rgb_i = rgb[idx : idx + 1]
            crop_i = crop[idx : idx + 1]
            texture_view = rgb_i + boost * (crop_i - rgb_i) * (0.35 + 0.65 * focus_i)
            texture_view = texture_view * (0.25 + 0.75 * torch.clamp(0.55 * fg_i + 0.45 * focus_i, 0.0, 1.0))
            mixed_rgb.append(torch.clamp((1.0 - blend) * rgb_i + blend * texture_view, 0.0, 1.0))
        rgb_out = torch.cat(mixed_rgb, dim=0)
        return (rgb_out - mean) / std

    def _apply_orientation_adapter(self, emb: torch.Tensor, orientations: Sequence[str]) -> torch.Tensor:
        scales: List[torch.Tensor] = []
        biases: List[torch.Tensor] = []
        for ori in orientations:
            norm_ori = _norm_orientation(ori)
            if norm_ori == "left":
                scales.append(self.embed_scale_left)
                biases.append(self.embed_bias_left)
            elif norm_ori == "right":
                scales.append(self.embed_scale_right)
                biases.append(self.embed_bias_right)
            else:
                scales.append(self.embed_scale_other)
                biases.append(self.embed_bias_other)
        scale_t = torch.cat(scales, dim=0).to(device=emb.device, dtype=emb.dtype)
        bias_t = torch.cat(biases, dim=0).to(device=emb.device, dtype=emb.dtype)
        out = emb * (1.0 + 0.10 * torch.tanh(scale_t)) + 0.10 * bias_t
        return F.normalize(out, dim=1)

    @staticmethod
    def _last_stage_modules_for_tower(tower: nn.Module) -> List[nn.Module]:
        modules: List[nn.Module] = []
        proj = getattr(tower, "proj", None)
        if isinstance(proj, nn.Module):
            modules.append(proj)
        hf = getattr(tower, "hf", None)
        if isinstance(hf, nn.Module):
            backbone = getattr(hf, "backbone", None)
            if isinstance(backbone, nn.Module):
                blocks = getattr(backbone, "blocks", None)
                if isinstance(blocks, nn.Sequential) and len(blocks) > 0:
                    modules.append(blocks[-1])
                for name in ("conv_head", "bn2"):
                    mod = getattr(backbone, name, None)
                    if isinstance(mod, nn.Module):
                        modules.append(mod)
            bn = getattr(hf, "bn", None)
            if isinstance(bn, nn.Module):
                modules.append(bn)
        return modules

    def encode_routed(self, imgs: torch.Tensor, orientations: Sequence[str]) -> torch.Tensor:
        device = imgs.device
        n = int(imgs.shape[0])
        out: Optional[torch.Tensor] = None
        left_idx = [i for i, o in enumerate(orientations) if _norm_orientation(o) == "left"]
        right_idx = [i for i, o in enumerate(orientations) if _norm_orientation(o) == "right"]
        other_idx = [i for i, o in enumerate(orientations) if _norm_orientation(o) not in {"left", "right"}]

        left_was_training = self.left_tower.training
        right_was_training = self.right_tower.training
        self.left_tower.eval()
        self.right_tower.eval()

        try:
            if left_idx:
                left_input = self._prepare_tower_input(imgs[left_idx], [orientations[i] for i in left_idx], self.left_tower)
                left_emb = F.normalize(self.left_tower(left_input), dim=1)
                left_emb = self._apply_orientation_adapter(left_emb, [orientations[i] for i in left_idx])
                out = torch.zeros((n, int(left_emb.shape[1])), device=device, dtype=left_emb.dtype)
                out[left_idx] = left_emb
            if right_idx:
                right_input = self._prepare_tower_input(imgs[right_idx], [orientations[i] for i in right_idx], self.right_tower)
                right_emb = F.normalize(self.right_tower(right_input), dim=1)
                right_emb = self._apply_orientation_adapter(right_emb, [orientations[i] for i in right_idx])
                if out is None:
                    out = torch.zeros((n, int(right_emb.shape[1])), device=device, dtype=right_emb.dtype)
                out[right_idx] = right_emb
            if other_idx:
                other_oris = [orientations[i] for i in other_idx]
                other_left_input = self._prepare_tower_input(imgs[other_idx], other_oris, self.left_tower)
                other_right_input = self._prepare_tower_input(imgs[other_idx], other_oris, self.right_tower)
                other_left = F.normalize(self.left_tower(other_left_input), dim=1)
                other_right = F.normalize(self.right_tower(other_right_input), dim=1)
                other_emb = F.normalize(0.5 * (other_left + other_right), dim=1)
                other_emb = self._apply_orientation_adapter(other_emb, other_oris)
                if out is None:
                    out = torch.zeros((n, int(other_emb.shape[1])), device=device, dtype=other_emb.dtype)
                out[other_idx] = other_emb
            if out is None:
                raise RuntimeError("Empty batch routed into side-aware encoder")
            return out
        finally:
            if left_was_training:
                self.left_tower.train()
            if right_was_training:
                self.right_tower.train()

    def _pair_logits_from_embeddings(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        ori_a: Sequence[str],
        ori_b: Sequence[str],
    ) -> torch.Tensor:
        pair_feat = torch.cat([emb_a, emb_b, torch.abs(emb_a - emb_b), emb_a * emb_b], dim=1)
        logits = torch.empty((pair_feat.shape[0],), device=pair_feat.device, dtype=pair_feat.dtype)
        same_idx = []
        cross_idx = []
        other_idx = []
        for idx, (oa, ob) in enumerate(zip(ori_a, ori_b)):
            na = _norm_orientation(oa)
            nb = _norm_orientation(ob)
            if na == "other" or nb == "other":
                other_idx.append(idx)
            elif na == nb:
                same_idx.append(idx)
            else:
                cross_idx.append(idx)
        if same_idx:
            logits[same_idx] = self.same_head(pair_feat[same_idx]).squeeze(1).to(dtype=pair_feat.dtype)
        if cross_idx:
            logits[cross_idx] = self.cross_head(pair_feat[cross_idx]).squeeze(1).to(dtype=pair_feat.dtype)
        if other_idx:
            logits[other_idx] = self.other_head(pair_feat[other_idx]).squeeze(1).to(dtype=pair_feat.dtype)
        return logits

    def forward(
        self,
        img_a: torch.Tensor,
        img_b: torch.Tensor,
        ori_a: Sequence[str],
        ori_b: Sequence[str],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb_a = self.encode_routed(img_a, ori_a)
        emb_b = self.encode_routed(img_b, ori_b)
        logits = self._pair_logits_from_embeddings(emb_a, emb_b, ori_a, ori_b)
        return logits, emb_a, emb_b

    @torch.no_grad()
    def score_pairs_from_embeddings(
        self,
        emb: np.ndarray,
        orientations: Sequence[str],
        pairs: Sequence[Tuple[int, int]],
        device: str,
        batch_size: int = 4096,
    ) -> np.ndarray:
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        emb_t = torch.from_numpy(np.asarray(emb, dtype=np.float32)).to(device)
        scores: List[np.ndarray] = []
        for start in range(0, len(pairs), int(batch_size)):
            chunk = pairs[start : start + int(batch_size)]
            a_idx = torch.tensor([int(a) for a, _ in chunk], device=device, dtype=torch.long)
            b_idx = torch.tensor([int(b) for _, b in chunk], device=device, dtype=torch.long)
            logits = self._pair_logits_from_embeddings(
                emb_t[a_idx],
                emb_t[b_idx],
                [orientations[int(a)] for a, _ in chunk],
                [orientations[int(b)] for _, b in chunk],
            )
            scores.append(torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(scores, axis=0)

    def freeze_towers(self) -> None:
        for param in self.left_tower.parameters():
            param.requires_grad = False
        for param in self.right_tower.parameters():
            param.requires_grad = False
        self.left_tower.eval()
        self.right_tower.eval()

    def unfreeze_last_stage_towers(self) -> None:
        self.freeze_towers()
        for module in self._last_stage_modules_for_tower(self.left_tower):
            for param in module.parameters():
                param.requires_grad = True
        for module in self._last_stage_modules_for_tower(self.right_tower):
            for param in module.parameters():
                param.requires_grad = True


def _build_train_pair_list(
    *,
    labels: np.ndarray,
    orientations: Sequence[str],
    init_features: np.ndarray,
    topk: int,
    same_topk: int,
    cross_topk: int,
    max_same_pairs_per_id: int,
    max_total_pairs: int,
    rng: np.random.Generator,
) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    sim = np.asarray(init_features @ init_features.T, dtype=np.float32)
    candidate_pairs = set(
        _orientation_aware_candidate_pairs(
            sim,
            orientations,
            topk_global=max(1, int(topk)),
            topk_same=max(0, int(same_topk)),
            topk_cross=max(0, int(cross_topk)),
        )
    )

    label_to_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, lab in enumerate(np.asarray(labels, dtype=int).tolist()):
        if int(lab) >= 0:
            label_to_indices[int(lab)].append(int(idx))
    positive_pairs: List[Tuple[int, int]] = []
    for idxs in label_to_indices.values():
        if len(idxs) <= 1:
            continue
        local_pairs = [(min(a, b), max(a, b)) for ai, a in enumerate(idxs) for b in idxs[ai + 1 :]]
        if len(local_pairs) > int(max_same_pairs_per_id):
            keep = rng.choice(len(local_pairs), size=int(max_same_pairs_per_id), replace=False)
            local_pairs = [local_pairs[int(i)] for i in keep.tolist()]
        positive_pairs.extend(local_pairs)
    candidate_pairs.update(positive_pairs)

    pair_list = sorted(candidate_pairs)
    y = np.asarray([1 if int(labels[a]) == int(labels[b]) else 0 for a, b in pair_list], dtype=np.int32)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    per_class_cap = max(1, int(max_total_pairs) // 2)
    if pos_idx.size > per_class_cap:
        pos_idx = rng.choice(pos_idx, size=per_class_cap, replace=False)
    if neg_idx.size > per_class_cap:
        neg_idx = rng.choice(neg_idx, size=per_class_cap, replace=False)
    keep = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(keep)
    selected_pairs = [pair_list[int(i)] for i in keep.tolist()]
    selected_y = y[keep].astype(np.float32)
    weights = []
    for a, b in selected_pairs:
        oa = _norm_orientation(orientations[int(a)])
        ob = _norm_orientation(orientations[int(b)])
        weights.append(0.6 if ("other" in {oa, ob}) else 1.0)
    return selected_pairs, selected_y, np.asarray(weights, dtype=np.float32)


@torch.no_grad()
def _extract_routed_embeddings(
    model: LynxSideAwarePairModel,
    image_ds: _LynxImageDataset,
    *,
    device: str,
    batch_size: int,
    num_workers: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    loader = DataLoader(
        image_ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=True,
    )
    feats: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    orientations: List[str] = []
    model.eval()
    for imgs, labs, oris, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        emb = model.encode_routed(imgs, list(oris))
        feats.append(emb.detach().cpu().numpy().astype(np.float32))
        labels.append(np.asarray(labs, dtype=np.int32))
        orientations.extend([str(x) for x in oris])
    return _normalize_rows(np.concatenate(feats, axis=0)), np.concatenate(labels, axis=0), orientations


def _orientation_aware_candidate_pairs(
    sim: np.ndarray,
    orientations: Sequence[str],
    *,
    topk_global: int,
    topk_same: int,
    topk_cross: int,
) -> List[Tuple[int, int]]:
    n = int(sim.shape[0])
    candidate_pairs: set[Tuple[int, int]] = set()
    if int(topk_global) > 0:
        global_neighbors = _topk_neighbors(sim, topk=max(1, int(topk_global)))
        for i, neigh in enumerate(global_neighbors):
            for j in neigh.tolist():
                ii, jj = int(i), int(j)
                if ii == jj:
                    continue
                candidate_pairs.add((min(ii, jj), max(ii, jj)))
    side_to_indices: Dict[str, List[int]] = {"left": [], "right": [], "other": []}
    for idx, ori in enumerate(orientations):
        side_to_indices[_norm_orientation(ori)].append(int(idx))
    for i in range(n):
        ori_i = _norm_orientation(orientations[int(i)])
        if ori_i not in {"left", "right"}:
            continue
        same_pool = [j for j in side_to_indices[ori_i] if int(j) != int(i)]
        cross_pool = side_to_indices["right" if ori_i == "left" else "left"]
        if int(topk_same) > 0 and same_pool:
            vals = sim[int(i), np.asarray(same_pool, dtype=np.int64)]
            order = np.argsort(vals)[-min(len(same_pool), int(topk_same)) :]
            for pos in order.tolist():
                j = int(same_pool[int(pos)])
                candidate_pairs.add((min(int(i), j), max(int(i), j)))
        if int(topk_cross) > 0 and cross_pool:
            vals = sim[int(i), np.asarray(cross_pool, dtype=np.int64)]
            order = np.argsort(vals)[-min(len(cross_pool), int(topk_cross)) :]
            for pos in order.tolist():
                j = int(cross_pool[int(pos)])
                candidate_pairs.add((min(int(i), j), max(int(i), j)))
    return sorted(candidate_pairs)


def _predict_pair_graph(
    model: LynxSideAwarePairModel,
    *,
    emb: np.ndarray,
    orientations: Sequence[str],
    topk: int,
    same_topk: int,
    cross_topk: int,
    device: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    sim_embed = np.asarray(emb @ emb.T, dtype=np.float32)
    pair_list = _orientation_aware_candidate_pairs(
        sim_embed,
        orientations,
        topk_global=max(1, int(topk)),
        topk_same=max(0, int(same_topk)),
        topk_cross=max(0, int(cross_topk)),
    )
    prob = model.score_pairs_from_embeddings(emb, orientations, pair_list, device=device)
    sim = np.eye(emb.shape[0], dtype=np.float32)
    for (i, j), score in zip(pair_list, prob.tolist()):
        sim[i, j] = float(score)
        sim[j, i] = float(score)
    return sim, {
        "candidate_pairs": int(len(pair_list)),
        "score_p50": float(np.percentile(prob, 50)) if prob.size > 0 else float("nan"),
        "score_p90": float(np.percentile(prob, 90)) if prob.size > 0 else float("nan"),
    }


def _cluster_sizes(labels: np.ndarray) -> List[Tuple[int, int]]:
    arr = np.asarray(labels, dtype=int)
    uniq, counts = np.unique(arr, return_counts=True)
    return sorted([(int(u), int(c)) for u, c in zip(uniq.tolist(), counts.tolist())], key=lambda x: (-x[1], x[0]))


def _within_mean(block: np.ndarray) -> float:
    if block.shape[0] <= 1:
        return 1.0
    tri = block[np.triu_indices(block.shape[0], k=1)]
    if tri.size == 0:
        return 1.0
    return float(np.mean(tri))


def _split_cluster_if_beneficial(
    labels: np.ndarray,
    sim: np.ndarray,
    cid: int,
    *,
    split_threshold: float,
    split_min_size: int,
    split_cross_max: float,
    split_within_min: float,
) -> Tuple[np.ndarray, bool]:
    member_idx = np.where(labels == int(cid))[0]
    if member_idx.size < int(split_min_size):
        return labels, False
    sub = np.asarray(sim[np.ix_(member_idx, member_idx)], dtype=np.float32)
    adj = sub >= float(split_threshold)
    np.fill_diagonal(adj, False)
    comps = _connected_components_from_adjacency(adj)
    comps = [comp for comp in comps if len(comp) > 0]
    if len(comps) <= 1:
        return labels, False
    if max(len(comp) for comp in comps) / max(1, member_idx.size) > 0.98:
        return labels, False
    within_vals = []
    cross_vals = []
    for comp in comps:
        idx = np.asarray(comp, dtype=np.int64)
        within_vals.append(_within_mean(sub[np.ix_(idx, idx)]))
    for a in range(len(comps)):
        idx_a = np.asarray(comps[a], dtype=np.int64)
        for b in range(a + 1, len(comps)):
            idx_b = np.asarray(comps[b], dtype=np.int64)
            cross_vals.append(float(np.mean(sub[np.ix_(idx_a, idx_b)])))
    mean_within = float(np.mean(within_vals)) if within_vals else 1.0
    mean_cross = float(np.mean(cross_vals)) if cross_vals else 0.0
    if mean_within < float(split_within_min):
        return labels, False
    if mean_cross > float(split_cross_max):
        return labels, False
    out = labels.copy()
    next_label = int(np.max(out)) + 1
    first = True
    for comp in comps:
        comp_members = member_idx[np.asarray(comp, dtype=np.int64)]
        if first:
            out[comp_members] = int(cid)
            first = False
        else:
            out[comp_members] = int(next_label)
            next_label += 1
    return out, True


def _merge_clusters_if_beneficial(
    labels: np.ndarray,
    sim: np.ndarray,
    *,
    merge_threshold: float,
    merge_support: int,
    merge_max_size: int,
) -> Tuple[np.ndarray, bool]:
    sizes = _cluster_sizes(labels)
    label_to_idx = {cid: np.where(labels == int(cid))[0] for cid, _ in sizes}
    best_pair: Optional[Tuple[int, int]] = None
    best_score = float("-inf")
    for pos_a in range(len(sizes)):
        cid_a, size_a = sizes[pos_a]
        idx_a = label_to_idx[int(cid_a)]
        for pos_b in range(pos_a + 1, len(sizes)):
            cid_b, size_b = sizes[pos_b]
            if size_a + size_b > int(merge_max_size):
                continue
            idx_b = label_to_idx[int(cid_b)]
            block = np.asarray(sim[np.ix_(idx_a, idx_b)], dtype=np.float32)
            support = int(np.count_nonzero(block >= float(merge_threshold)))
            if support < int(merge_support):
                continue
            score = float(np.mean(block[block >= float(merge_threshold)]))
            if score > best_score:
                best_score = score
                best_pair = (int(cid_a), int(cid_b))
    if best_pair is None:
        return labels, False
    a, b = best_pair
    out = labels.copy()
    out[out == int(b)] = int(a)
    return _remap_labels(out), True


def _remap_labels(labels: np.ndarray) -> np.ndarray:
    arr = np.asarray(labels, dtype=int)
    remap: Dict[int, int] = {}
    out = np.empty_like(arr, dtype=int)
    for idx, raw in enumerate(arr.tolist()):
        raw_i = int(raw)
        if raw_i not in remap:
            remap[raw_i] = len(remap)
        out[idx] = remap[raw_i]
    return out


def _attach_small_clusters(
    labels: np.ndarray,
    sim: np.ndarray,
    *,
    max_source_size: int,
    min_target_size: int,
    max_target_size: int,
    attach_threshold: float,
    attach_margin: float,
    attach_support: int,
    topk_per_member: int,
) -> Tuple[np.ndarray, int]:
    arr = np.asarray(labels, dtype=int).copy()
    moved = 0
    changed = True
    while changed:
        changed = False
        sizes = _cluster_sizes(arr)
        label_to_idx = {cid: np.where(arr == int(cid))[0] for cid, _ in sizes}
        source_cids = [cid for cid, size in sizes if 0 < size <= int(max_source_size)]
        for cid in source_cids:
            if cid not in label_to_idx:
                continue
            src_idx = label_to_idx[cid]
            if src_idx.size <= 0:
                continue
            best_target = None
            best_score = float("-inf")
            second_score = float("-inf")
            for tgt_cid, tgt_size in sizes:
                if int(tgt_cid) == int(cid):
                    continue
                if tgt_size < int(min_target_size) or tgt_size > int(max_target_size):
                    continue
                tgt_idx = label_to_idx[int(tgt_cid)]
                if tgt_idx.size <= 0:
                    continue
                block = np.asarray(sim[np.ix_(src_idx, tgt_idx)], dtype=np.float32)
                if block.size <= 0:
                    continue
                member_best = np.max(block, axis=1)
                support = int(np.count_nonzero(member_best >= float(attach_threshold)))
                if support < int(attach_support):
                    continue
                member_best = np.sort(member_best)[::-1]
                k = min(max(1, int(topk_per_member) * max(1, src_idx.size)), member_best.size)
                score = float(np.mean(member_best[:k]))
                if score > best_score:
                    second_score = best_score
                    best_score = score
                    best_target = int(tgt_cid)
                elif score > second_score:
                    second_score = score
            if best_target is None:
                continue
            if best_score < float(attach_threshold):
                continue
            if best_score - second_score < float(attach_margin):
                continue
            arr[src_idx] = int(best_target)
            moved += int(src_idx.size)
            changed = True
            break
        if changed:
            arr = _remap_labels(arr)
    return arr, int(moved)


def _cluster_graph_refine(
    sim: np.ndarray,
    *,
    init_threshold: float,
    split_threshold: float,
    split_min_size: int,
    split_cross_max: float,
    split_within_min: float,
    merge_threshold: float,
    merge_support: int,
    merge_max_size: int,
    attach_singleton_threshold: float,
    attach_singleton_margin: float,
    attach_singleton_support: int,
    attach_small_threshold: float,
    attach_small_margin: float,
    attach_small_support: int,
    attach_target_max_size: int,
    max_rounds: int,
) -> np.ndarray:
    labels = _cluster_from_similarity(sim, threshold=float(init_threshold), backend="louvain")
    for _ in range(max(1, int(max_rounds))):
        changed = False
        for cid, _ in _cluster_sizes(labels):
            labels, did_split = _split_cluster_if_beneficial(
                labels,
                sim,
                int(cid),
                split_threshold=float(split_threshold),
                split_min_size=int(split_min_size),
                split_cross_max=float(split_cross_max),
                split_within_min=float(split_within_min),
            )
            changed = changed or bool(did_split)
        labels, did_merge = _merge_clusters_if_beneficial(
            labels,
            sim,
            merge_threshold=float(merge_threshold),
            merge_support=int(merge_support),
            merge_max_size=int(merge_max_size),
        )
        changed = changed or bool(did_merge)
        labels, moved_singletons = _attach_small_clusters(
            labels,
            sim,
            max_source_size=1,
            min_target_size=2,
            max_target_size=int(attach_target_max_size),
            attach_threshold=float(attach_singleton_threshold),
            attach_margin=float(attach_singleton_margin),
            attach_support=int(attach_singleton_support),
            topk_per_member=3,
        )
        changed = changed or bool(moved_singletons > 0)
        labels, moved_small = _attach_small_clusters(
            labels,
            sim,
            max_source_size=2,
            min_target_size=2,
            max_target_size=int(attach_target_max_size),
            attach_threshold=float(attach_small_threshold),
            attach_margin=float(attach_small_margin),
            attach_support=int(attach_small_support),
            topk_per_member=2,
        )
        changed = changed or bool(moved_small > 0)
        if not changed:
            break
    return _remap_labels(np.asarray(labels, dtype=int))


def _train_one_epoch(
    model: LynxSideAwarePairModel,
    loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: str,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_same = 0
    total_cross = 0
    total_other = 0
    n_samples = 0
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for img_a, img_b, labels, weights, ori_a, ori_b in loader:
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        label_t = torch.as_tensor(labels, dtype=torch.float32, device=device)
        weight_t = torch.as_tensor(weights, dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=("cuda" in device and torch.cuda.is_available())):
            logits, _, _ = model(img_a, img_b, list(ori_a), list(ori_b))
            loss_vec = bce(logits, label_t) * weight_t
            loss = loss_vec.mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.item()) * len(labels)
        n_samples += int(len(labels))
        for oa, ob in zip(ori_a, ori_b):
            na, nb = _norm_orientation(oa), _norm_orientation(ob)
            if "other" in {na, nb}:
                total_other += 1
            elif na == nb:
                total_same += 1
            else:
                total_cross += 1
    return {
        "train_loss": float(total_loss / max(1, n_samples)),
        "train_pairs": int(n_samples),
        "train_same_pairs": int(total_same),
        "train_cross_pairs": int(total_cross),
        "train_other_pairs": int(total_other),
    }


def _train_head_epoch_cached(
    model: LynxSideAwarePairModel,
    loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: str,
) -> Dict[str, float]:
    model.train()
    model.left_tower.eval()
    model.right_tower.eval()
    total_loss = 0.0
    total_same = 0
    total_cross = 0
    total_other = 0
    n_samples = 0
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for emb_a, emb_b, labels, weights, ori_a, ori_b in loader:
        emb_a = torch.as_tensor(emb_a, dtype=torch.float32, device=device)
        emb_b = torch.as_tensor(emb_b, dtype=torch.float32, device=device)
        label_t = torch.as_tensor(labels, dtype=torch.float32, device=device)
        weight_t = torch.as_tensor(weights, dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=("cuda" in device and torch.cuda.is_available())):
            logits = model._pair_logits_from_embeddings(emb_a, emb_b, list(ori_a), list(ori_b))
            loss_vec = bce(logits, label_t) * weight_t
            loss = loss_vec.mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.item()) * len(labels)
        n_samples += int(len(labels))
        for oa, ob in zip(ori_a, ori_b):
            na, nb = _norm_orientation(oa), _norm_orientation(ob)
            if "other" in {na, nb}:
                total_other += 1
            elif na == nb:
                total_same += 1
            else:
                total_cross += 1
    return {
        "train_loss": float(total_loss / max(1, n_samples)),
        "train_pairs": int(n_samples),
        "train_same_pairs": int(total_same),
        "train_cross_pairs": int(total_cross),
        "train_other_pairs": int(total_other),
    }


def _evaluate_val_graph(
    model: LynxSideAwarePairModel,
    val_image_ds: _LynxImageDataset,
    val_labels: np.ndarray,
    *,
    device: str,
    eval_batch_size: int,
    num_workers: int,
    topk: int,
    same_topk: int,
    cross_topk: int,
    init_thresholds: Sequence[float],
    split_thresholds: Sequence[float],
    split_min_sizes: Sequence[int],
    split_cross_max: float,
    split_within_min: float,
    merge_threshold: float,
    merge_support: int,
    merge_max_size: int,
    attach_singleton_threshold: float,
    attach_singleton_margin: float,
    attach_singleton_support: int,
    attach_small_threshold: float,
    attach_small_margin: float,
    attach_small_support: int,
    attach_target_max_size: int,
    target_cluster_count: float,
    target_singleton_ratio: float,
    target_largest_ratio: float,
    weight_cluster_count: float,
    weight_singleton_ratio: float,
    weight_largest_ratio: float,
    max_rounds: int,
) -> Dict[str, Any]:
    emb, _, orientations = _extract_routed_embeddings(
        model,
        val_image_ds,
        device=device,
        batch_size=int(eval_batch_size),
        num_workers=int(num_workers),
    )
    sim, pair_debug = _predict_pair_graph(
        model,
        emb=emb,
        orientations=orientations,
        topk=int(topk),
        same_topk=int(same_topk),
        cross_topk=int(cross_topk),
        device=device,
    )
    best: Optional[Dict[str, Any]] = None
    for init_thr in init_thresholds:
        for split_thr in split_thresholds:
            for split_min_size in split_min_sizes:
                pred = _cluster_graph_refine(
                    sim,
                    init_threshold=float(init_thr),
                    split_threshold=float(split_thr),
                    split_min_size=int(split_min_size),
                    split_cross_max=float(split_cross_max),
                    split_within_min=float(split_within_min),
                    merge_threshold=float(merge_threshold),
                    merge_support=int(merge_support),
                    merge_max_size=int(merge_max_size),
                    attach_singleton_threshold=float(attach_singleton_threshold),
                    attach_singleton_margin=float(attach_singleton_margin),
                    attach_singleton_support=int(attach_singleton_support),
                    attach_small_threshold=float(attach_small_threshold),
                    attach_small_margin=float(attach_small_margin),
                    attach_small_support=int(attach_small_support),
                    attach_target_max_size=int(attach_target_max_size),
                    max_rounds=int(max_rounds),
                )
                ari = float(adjusted_rand_score(val_labels, pred))
                row = {
                    "init_threshold": float(init_thr),
                    "split_threshold": float(split_thr),
                    "split_min_size": int(split_min_size),
                    "ari_all": float(ari),
                    **_summarize_clusters(pred),
                }
                row["selection_score"] = _selection_score(
                    ari_all=float(row["ari_all"]),
                    cluster_count=float(row["cluster_count"]),
                    singleton_ratio=float(row["singleton_ratio"]),
                    largest_ratio=float(row["largest_ratio"]),
                    target_cluster_count=float(target_cluster_count),
                    target_singleton_ratio=float(target_singleton_ratio),
                    target_largest_ratio=float(target_largest_ratio),
                    weight_cluster_count=float(weight_cluster_count),
                    weight_singleton_ratio=float(weight_singleton_ratio),
                    weight_largest_ratio=float(weight_largest_ratio),
                )
                if best is None or float(row["selection_score"]) > float(best["selection_score"]):
                    best = dict(row)
    if best is None:
        raise RuntimeError("No validation result produced")
    return {
        "best": best,
        "pair_debug": pair_debug,
        "embeddings": emb,
        "orientations": orientations,
        "pair_sim": sim,
    }


def _evaluate_graph_from_cached_embeddings(
    model: LynxSideAwarePairModel,
    *,
    emb: np.ndarray,
    orientations: Sequence[str],
    labels: np.ndarray,
    device: str,
    topk: int,
    same_topk: int,
    cross_topk: int,
    init_thresholds: Sequence[float],
    split_thresholds: Sequence[float],
    split_min_sizes: Sequence[int],
    split_cross_max: float,
    split_within_min: float,
    merge_threshold: float,
    merge_support: int,
    merge_max_size: int,
    attach_singleton_threshold: float,
    attach_singleton_margin: float,
    attach_singleton_support: int,
    attach_small_threshold: float,
    attach_small_margin: float,
    attach_small_support: int,
    attach_target_max_size: int,
    target_cluster_count: float,
    target_singleton_ratio: float,
    target_largest_ratio: float,
    weight_cluster_count: float,
    weight_singleton_ratio: float,
    weight_largest_ratio: float,
    max_rounds: int,
) -> Dict[str, Any]:
    sim, pair_debug = _predict_pair_graph(
        model,
        emb=emb,
        orientations=orientations,
        topk=int(topk),
        same_topk=int(same_topk),
        cross_topk=int(cross_topk),
        device=device,
    )
    best: Optional[Dict[str, Any]] = None
    for init_thr in init_thresholds:
        for split_thr in split_thresholds:
            for split_min_size in split_min_sizes:
                pred = _cluster_graph_refine(
                    sim,
                    init_threshold=float(init_thr),
                    split_threshold=float(split_thr),
                    split_min_size=int(split_min_size),
                    split_cross_max=float(split_cross_max),
                    split_within_min=float(split_within_min),
                    merge_threshold=float(merge_threshold),
                    merge_support=int(merge_support),
                    merge_max_size=int(merge_max_size),
                    attach_singleton_threshold=float(attach_singleton_threshold),
                    attach_singleton_margin=float(attach_singleton_margin),
                    attach_singleton_support=int(attach_singleton_support),
                    attach_small_threshold=float(attach_small_threshold),
                    attach_small_margin=float(attach_small_margin),
                    attach_small_support=int(attach_small_support),
                    attach_target_max_size=int(attach_target_max_size),
                    max_rounds=int(max_rounds),
                )
                ari = float(adjusted_rand_score(labels, pred))
                row = {
                    "init_threshold": float(init_thr),
                    "split_threshold": float(split_thr),
                    "split_min_size": int(split_min_size),
                    "ari_all": float(ari),
                    **_summarize_clusters(pred),
                }
                row["selection_score"] = _selection_score(
                    ari_all=float(row["ari_all"]),
                    cluster_count=float(row["cluster_count"]),
                    singleton_ratio=float(row["singleton_ratio"]),
                    largest_ratio=float(row["largest_ratio"]),
                    target_cluster_count=float(target_cluster_count),
                    target_singleton_ratio=float(target_singleton_ratio),
                    target_largest_ratio=float(target_largest_ratio),
                    weight_cluster_count=float(weight_cluster_count),
                    weight_singleton_ratio=float(weight_singleton_ratio),
                    weight_largest_ratio=float(weight_largest_ratio),
                )
                if best is None or float(row["selection_score"]) > float(best["selection_score"]):
                    best = dict(row)
    if best is None:
        raise RuntimeError("No validation result produced from cached embeddings")
    return {
        "best": best,
        "pair_debug": pair_debug,
        "embeddings": emb,
        "orientations": list(orientations),
        "pair_sim": sim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Lynx side-aware pair graph pipeline")
    parser.add_argument("--root", default="./animal-clef-2026")
    parser.add_argument("--dataset-name", default="LynxID2025")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--init-run-dir", default=DEFAULT_INIT_RUN)
    parser.add_argument("--pair-epochs", type=int, default=4)
    parser.add_argument("--pair-batch-size", type=int, default=10)
    parser.add_argument("--pair-lr", type=float, default=2e-5)
    parser.add_argument("--pair-head-lr", type=float, default=1e-4)
    parser.add_argument("--cached-head-only", action="store_true")
    parser.add_argument("--unfreeze-last-stage-epochs", type=int, default=1)
    parser.add_argument("--unfreeze-pair-batch-size", type=int, default=8)
    parser.add_argument("--unfreeze-pair-lr", type=float, default=5e-6)
    parser.add_argument("--unfreeze-head-lr", type=float, default=1e-4)
    parser.add_argument("--unfreeze-max-train-pairs", type=int, default=12000)
    parser.add_argument("--topk-train", type=int, default=24)
    parser.add_argument("--topk-train-same", type=int, default=12)
    parser.add_argument("--topk-train-cross", type=int, default=16)
    parser.add_argument("--topk-val", type=int, default=32)
    parser.add_argument("--topk-val-same", type=int, default=16)
    parser.add_argument("--topk-val-cross", type=int, default=24)
    parser.add_argument("--max-same-pairs-per-id", type=int, default=240)
    parser.add_argument("--max-train-pairs", type=int, default=60000)
    parser.add_argument("--init-thresholds", default="0.70,0.75,0.80")
    parser.add_argument("--split-thresholds", default="0.88,0.90,0.92")
    parser.add_argument("--split-min-sizes", default="24,32,40")
    parser.add_argument("--split-cross-max", type=float, default=0.72)
    parser.add_argument("--split-within-min", type=float, default=0.90)
    parser.add_argument("--merge-threshold", type=float, default=0.93)
    parser.add_argument("--merge-support", type=int, default=6)
    parser.add_argument("--merge-max-size", type=int, default=12)
    parser.add_argument("--attach-singleton-threshold", type=float, default=0.58)
    parser.add_argument("--attach-singleton-margin", type=float, default=0.03)
    parser.add_argument("--attach-singleton-support", type=int, default=2)
    parser.add_argument("--attach-small-threshold", type=float, default=0.60)
    parser.add_argument("--attach-small-margin", type=float, default=0.04)
    parser.add_argument("--attach-small-support", type=int, default=3)
    parser.add_argument("--attach-target-max-size", type=int, default=12)
    parser.add_argument("--target-cluster-count", type=float, default=float(DEFAULT_TARGET_CLUSTER_COUNT))
    parser.add_argument("--target-singleton-ratio", type=float, default=float(DEFAULT_TARGET_SINGLETON_RATIO))
    parser.add_argument("--target-largest-ratio", type=float, default=float(DEFAULT_TARGET_LARGEST_RATIO))
    parser.add_argument("--weight-cluster-count", type=float, default=0.10)
    parser.add_argument("--weight-singleton-ratio", type=float, default=0.25)
    parser.add_argument("--weight-largest-ratio", type=float, default=0.25)
    parser.add_argument("--max-refine-rounds", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--fulltrain-save-csv", action="store_true")
    parser.add_argument("--debug-max-train-images", type=int, default=0)
    parser.add_argument("--debug-max-val-images", type=int, default=0)
    parser.add_argument("--out-dir", default="runs/lynx_sidepair_graph_pipeline_20260424")
    args = parser.parse_args()

    seed_everything(42)
    rng = np.random.default_rng(42)
    os.makedirs(args.out_dir, exist_ok=True)

    dataset_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    identity_encoder = IdentityLabelEncoder(dataset_full.metadata["identity"])
    train_split = dataset_full.get_subset(dataset_full.df["split"] == "train")
    full_ds = train_split.get_subset(train_split.df["dataset"] == str(args.dataset_name))
    run_args = _load_encoder_from_run(str(args.init_run_dir), str(args.dataset_name), "cpu")[1]
    train_ds, val_ds, split_info = split_train_cluster_val(
        full_ds,
        getattr(run_args, "val_frac"),
        seed=int(getattr(run_args, "seed", 42)),
        cap_per_identity=int(getattr(run_args, "val_cluster_cap_per_identity", 32)),
        min_per_identity=int(getattr(run_args, "val_cluster_min_per_identity", 12)),
    )
    if val_ds is None or len(val_ds) <= 1:
        raise RuntimeError("Validation split is empty")
    if int(args.debug_max_train_images) > 0:
        train_keep = min(len(train_ds), int(args.debug_max_train_images))
        train_ds = train_ds.get_subset(train_ds.df.iloc[:train_keep].index)
    if int(args.debug_max_val_images) > 0:
        val_keep = min(len(val_ds), int(args.debug_max_val_images))
        val_ds = val_ds.get_subset(val_ds.df.iloc[:val_keep].index)
    _log(
        f"[split] train={len(train_ds)} val={len(val_ds)} "
        f"debug_train_cap={int(args.debug_max_train_images)} debug_val_cap={int(args.debug_max_val_images)}"
    )

    base_encoder, run_args, input_size, mean, std, image_preprocess = _load_encoder_from_run(
        str(args.init_run_dir),
        dataset_name=str(args.dataset_name),
        device=str(args.device),
    )
    train_transform = _build_runtime_transform(run_args, input_size, is_training=True, mean=mean, std=std)
    eval_transform = _build_runtime_transform(run_args, input_size, is_training=False, mean=mean, std=std)
    train_image_ds = _LynxImageDataset(train_ds, transform=train_transform, image_preprocess=image_preprocess, identity_encoder=identity_encoder)
    val_image_ds = _LynxImageDataset(val_ds, transform=eval_transform, image_preprocess=image_preprocess, identity_encoder=identity_encoder)

    # Initial neighbor mining uses the pretrained encoder before pair fine-tuning.
    _log("[stage] extracting initial train embeddings")
    init_feats_train, init_labels_train, _, _ = _extract_dataset_embeddings_with_debug(
        encoder=base_encoder,
        wl_dataset=train_ds,
        transform=eval_transform,
        identity_encoder=identity_encoder,
        image_preprocess=image_preprocess,
        device=str(args.device),
        eval_batch_size=int(args.eval_batch_size),
        num_workers=int(args.num_workers),
        seed=42,
        eval_hflip_tta=False,
    )
    _log(f"[stage] initial train embeddings ready shape={tuple(init_feats_train.shape)}")
    pair_list, pair_labels, pair_weights = _build_train_pair_list(
        labels=np.asarray(init_labels_train, dtype=int),
        orientations=train_image_ds.orientations,
        init_features=_normalize_rows(init_feats_train),
        topk=int(args.topk_train),
        same_topk=int(args.topk_train_same),
        cross_topk=int(args.topk_train_cross),
        max_same_pairs_per_id=int(args.max_same_pairs_per_id),
        max_total_pairs=int(args.max_train_pairs),
        rng=rng,
    )
    _log(
        f"[stage] pair list ready count={len(pair_list)} "
        f"positive_rate={(float(np.mean(pair_labels)) if len(pair_labels) > 0 else float('nan')):.4f}"
    )
    unfreeze_pairs = pair_list
    unfreeze_pair_labels = pair_labels
    unfreeze_pair_weights = pair_weights
    if int(args.unfreeze_max_train_pairs) > 0 and len(unfreeze_pairs) > int(args.unfreeze_max_train_pairs):
        keep = rng.choice(len(unfreeze_pairs), size=int(args.unfreeze_max_train_pairs), replace=False)
        keep = np.sort(keep)
        unfreeze_pairs = [unfreeze_pairs[int(i)] for i in keep.tolist()]
        unfreeze_pair_labels = np.asarray(pair_labels, dtype=np.float32)[keep]
        unfreeze_pair_weights = np.asarray(pair_weights, dtype=np.float32)[keep]
        _log(f"[stage] unfreeze pair subset count={len(unfreeze_pairs)}")
    model = LynxSideAwarePairModel(base_encoder=base_encoder, embedding_dim=int(getattr(run_args, "embedding_dim", 512))).to(args.device)
    if bool(args.cached_head_only):
        model.freeze_towers()
    val_cached_emb = None
    val_cached_oris = None
    train_unfreeze_loader = None
    if bool(args.cached_head_only):
        _log("[stage] cached-head-only enabled")
        train_pair_ds = _EmbeddingPairDataset(
            _normalize_rows(init_feats_train),
            train_image_ds.orientations,
            pair_list,
            pair_labels,
            pair_weights,
        )
        _log("[stage] extracting cached val embeddings")
        val_cached_emb, _, val_cached_oris = _extract_routed_embeddings(
            model=model,
            image_ds=val_image_ds,
            device=str(args.device),
            batch_size=int(args.eval_batch_size),
            num_workers=int(args.num_workers),
        )
        train_loader = DataLoader(
            train_pair_ds,
            batch_size=min(int(args.pair_batch_size) * 32, max(64, len(train_pair_ds))),
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            drop_last=False,
        )
        if int(args.unfreeze_last_stage_epochs) > 0:
            train_unfreeze_loader = DataLoader(
                _PairDataset(train_image_ds, unfreeze_pairs, unfreeze_pair_labels, unfreeze_pair_weights),
                batch_size=int(args.unfreeze_pair_batch_size),
                shuffle=True,
                num_workers=int(args.num_workers),
                pin_memory=True,
                drop_last=False,
            )
    else:
        train_pair_ds = _PairDataset(train_image_ds, pair_list, pair_labels, pair_weights)
        train_loader = DataLoader(
            train_pair_ds,
            batch_size=int(args.pair_batch_size),
            shuffle=True,
            num_workers=int(args.num_workers),
            pin_memory=True,
            drop_last=False,
        )
    del base_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    head_params = list(model.same_head.parameters()) + list(model.cross_head.parameters()) + list(model.other_head.parameters())
    head_param_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids and p.requires_grad]
    optimizer = torch.optim.AdamW(
        ([{"params": backbone_params, "lr": float(args.pair_lr)}] if backbone_params else [])
        + [{"params": head_params, "lr": float(args.pair_head_lr)}],
        weight_decay=float(getattr(run_args, "weight_decay", 1e-4)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=("cuda" in str(args.device) and torch.cuda.is_available()))

    init_thresholds = [float(x) for x in str(args.init_thresholds).split(",") if str(x).strip()]
    split_thresholds = [float(x) for x in str(args.split_thresholds).split(",") if str(x).strip()]
    split_min_sizes = [int(x) for x in str(args.split_min_sizes).split(",") if str(x).strip()]
    val_labels = np.asarray(val_image_ds.labels, dtype=int)
    history: List[Dict[str, Any]] = []
    best_eval: Optional[Dict[str, Any]] = None
    best_state: Optional[Dict[str, Any]] = None

    for epoch in range(1, int(args.pair_epochs) + 1):
        _log(f"[epoch {epoch}] train start")
        if bool(args.cached_head_only):
            train_stats = _train_head_epoch_cached(model, train_loader, optimizer=optimizer, scaler=scaler, device=str(args.device))
        else:
            train_stats = _train_one_epoch(model, train_loader, optimizer=optimizer, scaler=scaler, device=str(args.device))
        _log(f"[epoch {epoch}] val start")
        if bool(args.cached_head_only):
            if val_cached_emb is None or val_cached_oris is None:
                raise RuntimeError("Cached validation embeddings missing")
            val_eval = _evaluate_graph_from_cached_embeddings(
                model,
                emb=val_cached_emb,
                orientations=val_cached_oris,
                labels=val_labels,
                device=str(args.device),
                topk=int(args.topk_val),
                same_topk=int(args.topk_val_same),
                cross_topk=int(args.topk_val_cross),
                init_thresholds=init_thresholds,
                split_thresholds=split_thresholds,
                split_min_sizes=split_min_sizes,
                split_cross_max=float(args.split_cross_max),
                split_within_min=float(args.split_within_min),
                merge_threshold=float(args.merge_threshold),
                merge_support=int(args.merge_support),
                merge_max_size=int(args.merge_max_size),
                attach_singleton_threshold=float(args.attach_singleton_threshold),
                attach_singleton_margin=float(args.attach_singleton_margin),
                attach_singleton_support=int(args.attach_singleton_support),
                attach_small_threshold=float(args.attach_small_threshold),
                attach_small_margin=float(args.attach_small_margin),
                attach_small_support=int(args.attach_small_support),
                attach_target_max_size=int(args.attach_target_max_size),
                target_cluster_count=float(args.target_cluster_count),
                target_singleton_ratio=float(args.target_singleton_ratio),
                target_largest_ratio=float(args.target_largest_ratio),
                weight_cluster_count=float(args.weight_cluster_count),
                weight_singleton_ratio=float(args.weight_singleton_ratio),
                weight_largest_ratio=float(args.weight_largest_ratio),
                max_rounds=int(args.max_refine_rounds),
            )
        else:
            val_eval = _evaluate_val_graph(
                model,
                val_image_ds,
                val_labels,
                device=str(args.device),
                eval_batch_size=int(args.eval_batch_size),
                num_workers=int(args.num_workers),
                topk=int(args.topk_val),
                same_topk=int(args.topk_val_same),
                cross_topk=int(args.topk_val_cross),
                init_thresholds=init_thresholds,
                split_thresholds=split_thresholds,
                split_min_sizes=split_min_sizes,
                split_cross_max=float(args.split_cross_max),
                split_within_min=float(args.split_within_min),
                merge_threshold=float(args.merge_threshold),
                merge_support=int(args.merge_support),
                merge_max_size=int(args.merge_max_size),
                attach_singleton_threshold=float(args.attach_singleton_threshold),
                attach_singleton_margin=float(args.attach_singleton_margin),
                attach_singleton_support=int(args.attach_singleton_support),
                attach_small_threshold=float(args.attach_small_threshold),
                attach_small_margin=float(args.attach_small_margin),
                attach_small_support=int(args.attach_small_support),
                attach_target_max_size=int(args.attach_target_max_size),
                target_cluster_count=float(args.target_cluster_count),
                target_singleton_ratio=float(args.target_singleton_ratio),
                target_largest_ratio=float(args.target_largest_ratio),
                weight_cluster_count=float(args.weight_cluster_count),
                weight_singleton_ratio=float(args.weight_singleton_ratio),
                weight_largest_ratio=float(args.weight_largest_ratio),
                max_rounds=int(args.max_refine_rounds),
            )
        row = {"epoch": int(epoch), **train_stats, **val_eval["best"], **val_eval["pair_debug"]}
        history.append(row)
        if best_eval is None or float(val_eval["best"]["selection_score"]) > float(best_eval["best"]["selection_score"]):
            best_eval = val_eval
            best_state = {
                "model": copy.deepcopy(model.state_dict()),
                "epoch": int(epoch),
                "stage": "warmup",
            }
        _log(json.dumps(row, ensure_ascii=False))

    if bool(args.cached_head_only) and int(args.unfreeze_last_stage_epochs) > 0:
        if train_unfreeze_loader is None:
            raise RuntimeError("Unfreeze loader missing")
        _log("[stage] last-stage unfreeze start")
        model.unfreeze_last_stage_towers()
        unfreeze_head_params = list(model.same_head.parameters()) + list(model.cross_head.parameters()) + list(model.other_head.parameters())
        unfreeze_head_ids = {id(p) for p in unfreeze_head_params}
        unfreeze_backbone_params = [p for p in model.parameters() if id(p) not in unfreeze_head_ids and p.requires_grad]
        unfreeze_optimizer = torch.optim.AdamW(
            ([{"params": unfreeze_backbone_params, "lr": float(args.unfreeze_pair_lr)}] if unfreeze_backbone_params else [])
            + [{"params": unfreeze_head_params, "lr": float(args.unfreeze_head_lr)}],
            weight_decay=float(getattr(run_args, "weight_decay", 1e-4)),
        )
        unfreeze_scaler = torch.cuda.amp.GradScaler(enabled=("cuda" in str(args.device) and torch.cuda.is_available()))
        for unfreeze_epoch in range(1, int(args.unfreeze_last_stage_epochs) + 1):
            _log(f"[unfreeze {unfreeze_epoch}] train start")
            train_stats = _train_one_epoch(
                model,
                train_unfreeze_loader,
                optimizer=unfreeze_optimizer,
                scaler=unfreeze_scaler,
                device=str(args.device),
            )
            _log(f"[unfreeze {unfreeze_epoch}] val start")
            val_eval = _evaluate_val_graph(
                model,
                val_image_ds,
                val_labels,
                device=str(args.device),
                eval_batch_size=int(args.eval_batch_size),
                num_workers=int(args.num_workers),
                topk=int(args.topk_val),
                same_topk=int(args.topk_val_same),
                cross_topk=int(args.topk_val_cross),
                init_thresholds=init_thresholds,
                split_thresholds=split_thresholds,
                split_min_sizes=split_min_sizes,
                split_cross_max=float(args.split_cross_max),
                split_within_min=float(args.split_within_min),
                merge_threshold=float(args.merge_threshold),
                merge_support=int(args.merge_support),
                merge_max_size=int(args.merge_max_size),
                attach_singleton_threshold=float(args.attach_singleton_threshold),
                attach_singleton_margin=float(args.attach_singleton_margin),
                attach_singleton_support=int(args.attach_singleton_support),
                attach_small_threshold=float(args.attach_small_threshold),
                attach_small_margin=float(args.attach_small_margin),
                attach_small_support=int(args.attach_small_support),
                attach_target_max_size=int(args.attach_target_max_size),
                target_cluster_count=float(args.target_cluster_count),
                target_singleton_ratio=float(args.target_singleton_ratio),
                target_largest_ratio=float(args.target_largest_ratio),
                weight_cluster_count=float(args.weight_cluster_count),
                weight_singleton_ratio=float(args.weight_singleton_ratio),
                weight_largest_ratio=float(args.weight_largest_ratio),
                max_rounds=int(args.max_refine_rounds),
            )
            row = {"epoch": int(args.pair_epochs) + int(unfreeze_epoch), "stage": "unfreeze_last_stage", **train_stats, **val_eval["best"], **val_eval["pair_debug"]}
            history.append(row)
            if best_eval is None or float(val_eval["best"]["selection_score"]) > float(best_eval["best"]["selection_score"]):
                best_eval = val_eval
                best_state = {
                    "model": copy.deepcopy(model.state_dict()),
                    "epoch": int(args.pair_epochs) + int(unfreeze_epoch),
                    "stage": "unfreeze_last_stage",
                }
            _log(json.dumps(row, ensure_ascii=False))

    if best_eval is None or best_state is None:
        raise RuntimeError("No validation result captured")
    model.load_state_dict(best_state["model"])

    summary: Dict[str, Any] = {
        "init_run_dir": str(args.init_run_dir),
        "split_info": split_info,
        "train_pairs": {
            "count": int(len(pair_list)),
            "positive_rate": float(np.mean(pair_labels)) if len(pair_labels) > 0 else float("nan"),
        },
        "history": history,
        "best": {
            "epoch": int(best_state["epoch"]),
            "stage": str(best_state.get("stage", "warmup")),
            **best_eval["best"],
            "pair_debug": best_eval["pair_debug"],
        },
    }

    if bool(args.fulltrain_save_csv):
        _log("[fulltrain] start")
        full_train_image_ds = _LynxImageDataset(full_ds, transform=train_transform, image_preprocess=image_preprocess, identity_encoder=identity_encoder)
        if bool(args.cached_head_only):
            _log("[fulltrain] extracting cached full-train embeddings")
            full_emb, init_labels_full, full_oris = _extract_routed_embeddings(
                model,
                full_train_image_ds,
                device=str(args.device),
                batch_size=int(args.eval_batch_size),
                num_workers=int(args.num_workers),
            )
            full_pairs, full_pair_labels, full_pair_weights = _build_train_pair_list(
                labels=np.asarray(init_labels_full, dtype=int),
                orientations=full_oris,
                init_features=full_emb,
                topk=int(args.topk_train),
                same_topk=int(args.topk_train_same),
                cross_topk=int(args.topk_train_cross),
                max_same_pairs_per_id=int(args.max_same_pairs_per_id),
                max_total_pairs=int(args.max_train_pairs),
                rng=rng,
            )
            _log(f"[fulltrain] pair list ready count={len(full_pairs)}")
            full_loader = DataLoader(
                _EmbeddingPairDataset(full_emb, full_oris, full_pairs, full_pair_labels, full_pair_weights),
                batch_size=min(int(args.pair_batch_size) * 32, max(64, len(full_pairs))),
                shuffle=True,
                num_workers=0,
                pin_memory=True,
                drop_last=False,
            )
            for _ in range(max(1, int(args.pair_epochs))):
                _train_head_epoch_cached(model, full_loader, optimizer=optimizer, scaler=scaler, device=str(args.device))
            if int(args.unfreeze_last_stage_epochs) > 0:
                _log("[fulltrain] last-stage unfreeze start")
                full_unfreeze_pairs = full_pairs
                full_unfreeze_labels = full_pair_labels
                full_unfreeze_weights = full_pair_weights
                if int(args.unfreeze_max_train_pairs) > 0 and len(full_unfreeze_pairs) > int(args.unfreeze_max_train_pairs):
                    keep = rng.choice(len(full_unfreeze_pairs), size=int(args.unfreeze_max_train_pairs), replace=False)
                    keep = np.sort(keep)
                    full_unfreeze_pairs = [full_unfreeze_pairs[int(i)] for i in keep.tolist()]
                    full_unfreeze_labels = np.asarray(full_pair_labels, dtype=np.float32)[keep]
                    full_unfreeze_weights = np.asarray(full_pair_weights, dtype=np.float32)[keep]
                model.unfreeze_last_stage_towers()
                full_unfreeze_loader = DataLoader(
                    _PairDataset(full_train_image_ds, full_unfreeze_pairs, full_unfreeze_labels, full_unfreeze_weights),
                    batch_size=int(args.unfreeze_pair_batch_size),
                    shuffle=True,
                    num_workers=int(args.num_workers),
                    pin_memory=True,
                    drop_last=False,
                )
                unfreeze_head_params = list(model.same_head.parameters()) + list(model.cross_head.parameters()) + list(model.other_head.parameters())
                unfreeze_head_ids = {id(p) for p in unfreeze_head_params}
                unfreeze_backbone_params = [p for p in model.parameters() if id(p) not in unfreeze_head_ids and p.requires_grad]
                full_unfreeze_optimizer = torch.optim.AdamW(
                    ([{"params": unfreeze_backbone_params, "lr": float(args.unfreeze_pair_lr)}] if unfreeze_backbone_params else [])
                    + [{"params": unfreeze_head_params, "lr": float(args.unfreeze_head_lr)}],
                    weight_decay=float(getattr(run_args, "weight_decay", 1e-4)),
                )
                full_unfreeze_scaler = torch.cuda.amp.GradScaler(enabled=("cuda" in str(args.device) and torch.cuda.is_available()))
                for _ in range(int(args.unfreeze_last_stage_epochs)):
                    _train_one_epoch(model, full_unfreeze_loader, optimizer=full_unfreeze_optimizer, scaler=full_unfreeze_scaler, device=str(args.device))
        else:
            init_feats_full, init_labels_full, _, _ = _extract_dataset_embeddings_with_debug(
                encoder=model.left_tower,
                wl_dataset=full_ds,
                transform=eval_transform,
                identity_encoder=identity_encoder,
                image_preprocess=image_preprocess,
                device=str(args.device),
                eval_batch_size=int(args.eval_batch_size),
                num_workers=int(args.num_workers),
                seed=42,
                eval_hflip_tta=False,
            )
            full_pairs, full_pair_labels, full_pair_weights = _build_train_pair_list(
                labels=np.asarray(init_labels_full, dtype=int),
                orientations=full_train_image_ds.orientations,
                init_features=_normalize_rows(init_feats_full),
                topk=int(args.topk_train),
                same_topk=int(args.topk_train_same),
                cross_topk=int(args.topk_train_cross),
                max_same_pairs_per_id=int(args.max_same_pairs_per_id),
                max_total_pairs=int(args.max_train_pairs),
                rng=rng,
            )
            _log(f"[fulltrain] pair list ready count={len(full_pairs)}")
            full_loader = DataLoader(
                _PairDataset(full_train_image_ds, full_pairs, full_pair_labels, full_pair_weights),
                batch_size=int(args.pair_batch_size),
                shuffle=True,
                num_workers=int(args.num_workers),
                pin_memory=True,
                drop_last=False,
            )
            for _ in range(max(1, int(best_state["epoch"]))):
                _train_one_epoch(model, full_loader, optimizer=optimizer, scaler=scaler, device=str(args.device))

        test_split = dataset_full.get_subset(dataset_full.df["split"] == "test")
        test_ds = test_split.get_subset(test_split.df["dataset"] == str(args.dataset_name))
        test_image_ds = _LynxImageDataset(test_ds, transform=eval_transform, image_preprocess=image_preprocess, identity_encoder=identity_encoder)
        test_emb, _, test_oris = _extract_routed_embeddings(
            model,
            test_image_ds,
            device=str(args.device),
            batch_size=int(args.eval_batch_size),
            num_workers=int(args.num_workers),
        )
        _log(f"[fulltrain] test embeddings ready shape={tuple(test_emb.shape)}")
        test_sim, test_pair_debug = _predict_pair_graph(
            model,
            emb=test_emb,
            orientations=test_oris,
            topk=int(args.topk_val),
            same_topk=int(args.topk_val_same),
            cross_topk=int(args.topk_val_cross),
            device=str(args.device),
        )
        pred_test = _cluster_graph_refine(
            test_sim,
            init_threshold=float(best_eval["best"]["init_threshold"]),
            split_threshold=float(best_eval["best"]["split_threshold"]),
            split_min_size=int(best_eval["best"]["split_min_size"]),
            split_cross_max=float(args.split_cross_max),
            split_within_min=float(args.split_within_min),
            merge_threshold=float(args.merge_threshold),
            merge_support=int(args.merge_support),
            merge_max_size=int(args.merge_max_size),
            attach_singleton_threshold=float(args.attach_singleton_threshold),
            attach_singleton_margin=float(args.attach_singleton_margin),
            attach_singleton_support=int(args.attach_singleton_support),
            attach_small_threshold=float(args.attach_small_threshold),
            attach_small_margin=float(args.attach_small_margin),
            attach_small_support=int(args.attach_small_support),
            attach_target_max_size=int(args.attach_target_max_size),
            max_rounds=int(args.max_refine_rounds),
        )
        submission_csv = os.path.join(str(args.out_dir), "submission_LynxID2025_sidepair_graph.csv")
        _write_submission(records=test_image_ds.records, labels=pred_test, out_csv=submission_csv, dataset_name=str(args.dataset_name))
        _log(f"[fulltrain] submission written {submission_csv}")
        summary["fulltrain"] = {
            "submission_csv": submission_csv,
            "test_pair_debug": test_pair_debug,
            "test_cluster_summary": _summarize_clusters(pred_test),
        }

    with open(os.path.join(str(args.out_dir), "lynx_sidepair_graph_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    pd.DataFrame(history).to_csv(os.path.join(str(args.out_dir), "lynx_sidepair_graph_history.csv"), index=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
