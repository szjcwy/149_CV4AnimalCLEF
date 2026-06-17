from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional at runtime
    cv2 = None


def _remove_batch_dim(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _remove_batch_dim(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        reduced = [_remove_batch_dim(v) for v in value]
        return type(value)(reduced)
    if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == 1:
        return value[0]
    return value


def _mutual_topk_pairs(similarity: np.ndarray, topk: int) -> List[Tuple[int, int]]:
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


def _aggregate_identity_local_scores(
    scores: Sequence[float],
    mode: str = "top3_mean",
    topk: int = 3,
) -> float:
    values = sorted((float(v) for v in scores), reverse=True)
    if not values:
        return 0.0
    mode_norm = str(mode or "top3_mean").strip().lower()
    topk_eff = max(1, min(int(topk), len(values)))
    top_values = values[:topk_eff]
    if mode_norm == "top1":
        return float(top_values[0])
    if mode_norm == "trimmed_mean":
        if len(top_values) <= 2:
            return float(np.mean(top_values))
        trimmed = top_values[1:-1]
        if not trimmed:
            trimmed = top_values
        return float(np.mean(trimmed))
    return float(np.mean(top_values))


@dataclass
class LocalRerankStats:
    enabled: bool
    backend: str
    sample_sample_pairs: int = 0
    sample_identity_pairs: int = 0
    local_calls: int = 0
    avg_local_calls_per_sample: float = 0.0
    sample_sample_local_scores: Optional[np.ndarray] = None
    sample_identity_local_scores: Optional[np.ndarray] = None
    sample_sample_local_raw_p50: float = float('nan')
    sample_sample_local_raw_p90: float = float('nan')
    sample_sample_local_raw_max: float = float('nan')
    sample_sample_local_raw_gt_050_ratio: float = 0.0
    sample_sample_local_raw_gt_055_ratio: float = 0.0
    sample_sample_local_raw_gt_060_ratio: float = 0.0


class LocalFeatureReranker:
    def __init__(
        self,
        root: str,
        device: str,
        backend: str = "none",
        image_size: int = 512,
        min_matches: int = 12,
        disable_cache: bool = False,
        image_cache_size: int = 512,
    ) -> None:
        self.root = Path(root)
        self.device = device
        self.backend = str(backend or "none")
        self.image_size = int(image_size)
        self.runtime_image_size = int(image_size)
        self.min_matches = int(min_matches)
        self.disable_cache = bool(disable_cache)
        self.cache: Dict[Tuple[str, str], float] = {}
        self.image_cache_size = max(0, int(image_cache_size))
        self.image_cache: "OrderedDict[Tuple[str, int], torch.Tensor]" = OrderedDict()
        self.descriptor_cache: "OrderedDict[Tuple[str, int, str], torch.Tensor]" = OrderedDict()
        self.available = False
        self.warning: Optional[str] = None
        self._extractor = None
        self._matcher = None
        self._rbd = None
        if self.backend == "none":
            self.warning = "local rerank disabled"
            return
        self._init_models()

    def _init_models(self) -> None:
        if self.backend == "lynx_patch_descriptor":
            self.available = True
            self.warning = "using Lynx patch descriptor rerank backend"
            return
        if self.backend != "aliked_lightglue":
            self.warning = f"unsupported rerank backend: {self.backend}"
            return
        try:
            from lightglue import ALIKED, LightGlue  # type: ignore
            try:
                from lightglue.utils import rbd  # type: ignore
            except Exception:
                rbd = _remove_batch_dim
            self._extractor = ALIKED(max_num_keypoints=2048).eval().to(self.device)
            self._matcher = LightGlue(features="aliked").eval().to(self.device)
            self._rbd = rbd
            self.available = True
        except Exception as exc:
            self.warning = f"failed to initialize ALIKED+LightGlue: {exc}"
            self.available = False

    def is_enabled(self) -> bool:
        if self.backend == "lynx_patch_descriptor":
            return bool(self.available)
        return bool(self.available and self._extractor is not None and self._matcher is not None)

    def _cache_key(self, a: Mapping[str, Any], b: Mapping[str, Any]) -> Tuple[str, str]:
        a_key = str(a.get("image_id") or a.get("path") or "")
        b_key = str(b.get("image_id") or b.get("path") or "")
        if a_key <= b_key:
            return a_key, b_key
        return b_key, a_key

    def _resolve_path(self, record: Mapping[str, Any]) -> Path:
        rel_path = Path(str(record.get("path", "")))
        if rel_path.is_absolute():
            return rel_path
        return self.root / rel_path

    def _foreground_mask_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        rgb = tensor.clamp(0.0, 1.0)
        luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        max_rgb = rgb.amax(dim=1, keepdim=True)
        fg = torch.where((max_rgb > 0.06) | (luma > 0.04), 1.0, 0.0).to(rgb.dtype)
        return torch.nn.functional.avg_pool2d(fg, kernel_size=9, stride=1, padding=4).clamp(0.0, 1.0)

    def _extract_flank_patch_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        fg = self._foreground_mask_tensor(tensor)
        patches: List[torch.Tensor] = []
        target_h = int(tensor.shape[-2])
        target_w = int(tensor.shape[-1])
        for idx in range(int(tensor.shape[0])):
            mask = fg[idx, 0] > 0.08
            coords = torch.nonzero(mask, as_tuple=False)
            if coords.numel() <= 0:
                patches.append(tensor[idx:idx + 1])
                continue
            y0 = int(coords[:, 0].min().item())
            y1 = int(coords[:, 0].max().item()) + 1
            x0 = int(coords[:, 1].min().item())
            x1 = int(coords[:, 1].max().item()) + 1
            box_h = max(1, y1 - y0)
            box_w = max(1, x1 - x0)
            inner_y0 = y0 + int(round(0.18 * box_h))
            inner_y1 = y0 + int(round(0.82 * box_h))
            inner_x0 = x0 + int(round(0.14 * box_w))
            inner_x1 = x0 + int(round(0.86 * box_w))
            if inner_y1 - inner_y0 < max(24, box_h // 3):
                inner_y0 = y0 + int(round(0.10 * box_h))
                inner_y1 = y0 + int(round(0.90 * box_h))
            if inner_x1 - inner_x0 < max(24, box_w // 3):
                inner_x0 = x0 + int(round(0.08 * box_w))
                inner_x1 = x0 + int(round(0.92 * box_w))
            inner_y0 = max(0, min(inner_y0, target_h - 2))
            inner_y1 = max(inner_y0 + 1, min(inner_y1, target_h))
            inner_x0 = max(0, min(inner_x0, target_w - 2))
            inner_x1 = max(inner_x0 + 1, min(inner_x1, target_w))
            crop = tensor[idx:idx + 1, :, inner_y0:inner_y1, inner_x0:inner_x1]
            crop_mask = fg[idx:idx + 1, :, inner_y0:inner_y1, inner_x0:inner_x1]
            crop = crop * (0.35 + 0.65 * crop_mask)
            patches.append(
                torch.nn.functional.interpolate(
                    crop,
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                )
            )
        return torch.cat(patches, dim=0)

    def _compute_patch_descriptor(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        patch = self._extract_flank_patch_tensor(tensor)
        gray = 0.299 * patch[:, 0:1] + 0.587 * patch[:, 1:2] + 0.114 * patch[:, 2:3]
        fg = self._foreground_mask_tensor(patch)
        local_mean = torch.nn.functional.avg_pool2d(gray, kernel_size=7, stride=1, padding=3)
        residual = (gray - local_mean) * fg
        sobel_x = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
            dtype=gray.dtype,
            device=gray.device,
        ).unsqueeze(0)
        sobel_y = torch.tensor(
            [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
            dtype=gray.dtype,
            device=gray.device,
        ).unsqueeze(0)
        grad_x = torch.nn.functional.conv2d(gray, sobel_x, padding=1)
        grad_y = torch.nn.functional.conv2d(gray, sobel_y, padding=1)
        grad_mag = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6) * fg
        stacked = torch.cat([residual, grad_mag], dim=1)
        pooled = torch.nn.functional.adaptive_avg_pool2d(stacked, output_size=(12, 24)).flatten(1)
        pooled = torch.nn.functional.normalize(pooled, dim=1)
        return pooled[0].detach().cpu()

    def _get_patch_descriptor(self, record: Mapping[str, Any]) -> torch.Tensor:
        path = self._resolve_path(record)
        cache_key = (str(path), int(self.runtime_image_size), str(self.backend))
        if cache_key in self.descriptor_cache:
            cached = self.descriptor_cache.pop(cache_key)
            self.descriptor_cache[cache_key] = cached
            return cached
        tensor = self._load_image_tensor(record, self.runtime_image_size)
        descriptor = self._compute_patch_descriptor(tensor)
        self.descriptor_cache[cache_key] = descriptor
        while len(self.descriptor_cache) > max(64, self.image_cache_size):
            self.descriptor_cache.popitem(last=False)
        return descriptor

    def _score_pair_patch_descriptor(self, record_a: Mapping[str, Any], record_b: Mapping[str, Any]) -> float:
        desc_a = self._get_patch_descriptor(record_a)
        desc_b = self._get_patch_descriptor(record_b)
        cos = float(torch.dot(desc_a, desc_b).item())
        return float(np.clip(0.5 * (cos + 1.0), 0.0, 1.0))

    def _lynx_orientation_score_scale(self, record_a: Mapping[str, Any], record_b: Mapping[str, Any]) -> float:
        if str(record_a.get("dataset", "") or "") != "LynxID2025":
            return 1.0
        if str(record_b.get("dataset", "") or "") != "LynxID2025":
            return 1.0
        orientation_a = str(record_a.get("orientation", "") or "").strip().lower()
        orientation_b = str(record_b.get("orientation", "") or "").strip().lower()
        side_labels = {"left", "right"}
        # For Lynx, left/right likely describe different visible flanks rather than
        # a simple facing direction. Cross-side geometry should therefore count as
        # weaker evidence than same-side local matches.
        if orientation_a in side_labels and orientation_b in side_labels and orientation_a != orientation_b:
            return 0.35
        return 1.0

    def _load_image_tensor(self, record: Mapping[str, Any], image_size: int) -> torch.Tensor:
        path = self._resolve_path(record)
        cache_key = (str(path), int(image_size))
        if self.image_cache_size > 0 and cache_key in self.image_cache:
            cached = self.image_cache.pop(cache_key)
            self.image_cache[cache_key] = cached
            return cached.unsqueeze(0).to(self.device, non_blocking=True)
        with Image.open(path) as img:
            img_rgb = img.convert("RGB")
            w, h = img_rgb.size
            longest = max(w, h, 1)
            scale = float(image_size) / float(longest)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            resized = img_rgb.resize((new_w, new_h), resample=Image.BILINEAR)
            canvas = Image.new("RGB", (image_size, image_size), color=(0, 0, 0))
            x = (image_size - new_w) // 2
            y = (image_size - new_h) // 2
            canvas.paste(resized, (x, y))
        tensor = TF.to_tensor(canvas)
        if self.image_cache_size > 0:
            self.image_cache[cache_key] = tensor
            while len(self.image_cache) > self.image_cache_size:
                self.image_cache.popitem(last=False)
        return tensor.unsqueeze(0).to(self.device, non_blocking=True)

    def _extract_matches(self, pred: Mapping[str, Any]) -> Tuple[int, float]:
        scores = None
        matches = pred.get("matches")
        if torch.is_tensor(matches):
            if matches.ndim >= 2:
                num_valid = int(matches.shape[0])
            else:
                num_valid = int(matches.numel() // 2)
        else:
            num_valid = 0

        if num_valid == 0:
            matches0 = pred.get("matches0")
            if torch.is_tensor(matches0):
                valid = matches0 >= 0
                num_valid = int(valid.sum().item())
                if "matching_scores0" in pred and torch.is_tensor(pred["matching_scores0"]):
                    scores = pred["matching_scores0"][valid]

        if scores is None:
            for key in ("scores", "matching_scores", "matching_scores0"):
                value = pred.get(key)
                if torch.is_tensor(value):
                    scores = value
                    break

        conf = float(scores.float().mean().item()) if torch.is_tensor(scores) and scores.numel() > 0 else 0.0
        return num_valid, conf

    def _extract_match_points(self, pred: Mapping[str, Any]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        keypoints0 = pred.get("keypoints0")
        keypoints1 = pred.get("keypoints1")
        if not (torch.is_tensor(keypoints0) and torch.is_tensor(keypoints1)):
            return None, None
        keypoints0 = keypoints0.detach().float().cpu()
        keypoints1 = keypoints1.detach().float().cpu()
        matches = pred.get("matches")
        if torch.is_tensor(matches) and matches.ndim == 2 and matches.shape[1] >= 2:
            idx0 = matches[:, 0].long()
            idx1 = matches[:, 1].long()
            if idx0.numel() == 0:
                return None, None
            pts0 = keypoints0[idx0].numpy().astype(np.float32)
            pts1 = keypoints1[idx1].numpy().astype(np.float32)
            return pts0, pts1
        matches0 = pred.get("matches0")
        if torch.is_tensor(matches0):
            matches0 = matches0.detach().long().cpu()
            valid = matches0 >= 0
            if not torch.any(valid):
                return None, None
            idx0 = torch.nonzero(valid, as_tuple=False).squeeze(1)
            idx1 = matches0[valid]
            pts0 = keypoints0[idx0].numpy().astype(np.float32)
            pts1 = keypoints1[idx1].numpy().astype(np.float32)
            return pts0, pts1
        return None, None

    def _estimate_ransac_inlier_ratio(self, pred: Mapping[str, Any]) -> float:
        if cv2 is None:
            return 0.0
        pts0, pts1 = self._extract_match_points(pred)
        if pts0 is None or pts1 is None:
            return 0.0
        n_matches = int(pts0.shape[0])
        if n_matches < 4:
            return 0.0
        try:
            mask = None
            if n_matches >= 8:
                method = getattr(cv2, "USAC_MAGSAC", cv2.FM_RANSAC)
                _, mask = cv2.findFundamentalMat(
                    pts0,
                    pts1,
                    method=method,
                    ransacReprojThreshold=2.0,
                    confidence=0.999,
                    maxIters=10000,
                )
            if mask is None and n_matches >= 4:
                _, mask = cv2.findHomography(
                    pts0,
                    pts1,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=4.0,
                    maxIters=5000,
                    confidence=0.995,
                )
            if mask is None:
                return 0.0
            mask_arr = np.asarray(mask).reshape(-1) > 0
            if mask_arr.size == 0:
                return 0.0
            return float(np.mean(mask_arr))
        except Exception:
            return 0.0

    def _run_match_once(self, record_a: Mapping[str, Any], record_b: Mapping[str, Any], image_size: int) -> float:
        if not self.is_enabled():
            return 0.0
        img0 = self._load_image_tensor(record_a, image_size)
        img1 = self._load_image_tensor(record_b, image_size)
        with torch.inference_mode():
            feats0 = self._extractor.extract(img0)
            feats1 = self._extractor.extract(img1)
            pred = self._matcher({"image0": feats0, "image1": feats1})
        if self._rbd is not None:
            pred = self._rbd(pred)
        pred = _remove_batch_dim(pred)
        num_valid_matches, conf_norm = self._extract_matches(pred)
        if num_valid_matches < self.min_matches:
            return 0.0
        inlier_ratio = self._estimate_ransac_inlier_ratio(pred)
        match_count_norm = min(float(num_valid_matches) / 80.0, 1.0)
        return float(0.30 * match_count_norm + 0.30 * conf_norm + 0.40 * inlier_ratio)

    def score_pair(self, record_a: Mapping[str, Any], record_b: Mapping[str, Any]) -> float:
        if not self.is_enabled():
            return 0.0
        key = self._cache_key(record_a, record_b)
        if not self.disable_cache and key in self.cache:
            return float(self.cache[key])
        try:
            if self.backend == "lynx_patch_descriptor":
                score = self._score_pair_patch_descriptor(record_a, record_b)
            else:
                score = self._run_match_once(record_a, record_b, self.runtime_image_size)
        except RuntimeError as exc:
            message = str(exc).lower()
            if "out of memory" in message and self.runtime_image_size > 384:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.runtime_image_size = 384
                if self.backend == "lynx_patch_descriptor":
                    score = self._score_pair_patch_descriptor(record_a, record_b)
                else:
                    score = self._run_match_once(record_a, record_b, self.runtime_image_size)
            else:
                self.available = False
                self.warning = f"local rerank disabled after runtime failure: {exc}"
                return 0.0
        except Exception as exc:
            self.available = False
            self.warning = f"local rerank disabled after runtime failure: {exc}"
            return 0.0
        score *= self._lynx_orientation_score_scale(record_a, record_b)
        if not self.disable_cache:
            self.cache[key] = float(score)
        return float(score)


def fuse_similarity_with_local_rerank(
    global_similarity: np.ndarray,
    sample_records: Sequence[Mapping[str, Any]],
    proto_labels: Sequence[int],
    exemplar_bank: Optional[Mapping[int, Sequence[Mapping[str, Any]]]],
    reranker: Optional[LocalFeatureReranker],
    topk: int,
    topid: int,
    alpha_ss: float,
    alpha_id: float,
    identity_agg: str = "top3_mean",
    identity_topk: int = 3,
    id_margin_low: float = 0.03,
    id_margin_high: float = 0.10,
    id_top1_low_scale: float = 0.50,
    id_top1_high_boost: float = 1.25,
    id_non_top1_scale: float = 0.0,
    enable_identity: bool = True,
) -> Tuple[np.ndarray, LocalRerankStats]:
    fused = np.array(global_similarity, copy=True)
    stats = LocalRerankStats(enabled=False, backend=str(getattr(reranker, "backend", "none")))
    if reranker is None or not reranker.is_enabled():
        return fused, stats
    n_proto = int(len(proto_labels))
    n_samples = int(len(sample_records))
    if n_samples <= 0:
        return fused, stats
    stats.enabled = True

    sample_sim = fused[n_proto:, n_proto:]
    stats.sample_sample_local_scores = np.zeros((n_samples, n_samples), dtype=np.float32)
    stats.sample_identity_local_scores = np.zeros((n_samples, n_proto), dtype=np.float32) if n_proto > 0 else np.zeros((n_samples, 0), dtype=np.float32)
    ss_pairs = _mutual_topk_pairs(sample_sim, topk=topk)
    stats.sample_sample_pairs = len(ss_pairs)
    sample_sample_local_raw_scores: List[float] = []
    for i, j in ss_pairs:
        local_score = reranker.score_pair(sample_records[i], sample_records[j])
        stats.local_calls += 1
        sample_sample_local_raw_scores.append(float(local_score))
        local_value = float(2.0 * local_score - 1.0)
        stats.sample_sample_local_scores[i, j] = local_value
        stats.sample_sample_local_scores[j, i] = local_value
        blended = float((1.0 - alpha_ss) * fused[n_proto + i, n_proto + j] + alpha_ss * (2.0 * local_score - 1.0))
        fused[n_proto + i, n_proto + j] = blended
        fused[n_proto + j, n_proto + i] = blended

    if sample_sample_local_raw_scores:
        raw_arr = np.asarray(sample_sample_local_raw_scores, dtype=np.float32)
        stats.sample_sample_local_raw_p50 = float(np.percentile(raw_arr, 50))
        stats.sample_sample_local_raw_p90 = float(np.percentile(raw_arr, 90))
        stats.sample_sample_local_raw_max = float(np.max(raw_arr))
        stats.sample_sample_local_raw_gt_050_ratio = float(np.mean(raw_arr > 0.50))
        stats.sample_sample_local_raw_gt_055_ratio = float(np.mean(raw_arr > 0.55))
        stats.sample_sample_local_raw_gt_060_ratio = float(np.mean(raw_arr > 0.60))

    if enable_identity and n_proto > 0 and exemplar_bank:
        sample_proto = fused[n_proto:, :n_proto]
        topid_eff = max(0, min(int(topid), n_proto))
        if topid_eff > 0:
            order = np.argsort(sample_proto, axis=1)
            top_proto_idx = order[:, -topid_eff:]
            for sample_idx in range(n_samples):
                best_proto_idx = int(order[sample_idx, -1])
                best_score = float(sample_proto[sample_idx, best_proto_idx])
                second_score = float(sample_proto[sample_idx, order[sample_idx, -2]]) if n_proto > 1 else -1.0
                best_margin = float(best_score - second_score)
                ranked_candidates = list(reversed(top_proto_idx[sample_idx].tolist()))
                for rank_idx, proto_idx in enumerate(ranked_candidates):
                    if int(proto_idx) == best_proto_idx:
                        if best_margin >= float(id_margin_high):
                            alpha_scale = float(id_top1_high_boost)
                        elif best_margin < float(id_margin_low):
                            alpha_scale = float(id_top1_low_scale)
                        else:
                            alpha_scale = 1.0
                    else:
                        alpha_scale = float(id_non_top1_scale)
                    effective_alpha = float(np.clip(float(alpha_id) * alpha_scale, 0.0, 1.0))
                    if effective_alpha <= 0.0:
                        continue
                    label = int(proto_labels[int(proto_idx)])
                    exemplars = exemplar_bank.get(label, [])
                    if not exemplars:
                        continue
                    exemplar_scores: List[float] = []
                    for exemplar in exemplars:
                        exemplar_scores.append(reranker.score_pair(sample_records[sample_idx], exemplar))
                        stats.local_calls += 1
                    local_identity_score = _aggregate_identity_local_scores(
                        exemplar_scores,
                        mode=identity_agg,
                        topk=identity_topk,
                    )
                    local_identity_value = float(2.0 * local_identity_score - 1.0)
                    stats.sample_identity_local_scores[sample_idx, int(proto_idx)] = local_identity_value
                    blended = float(
                        (1.0 - effective_alpha) * fused[n_proto + sample_idx, int(proto_idx)]
                        + effective_alpha * local_identity_value
                    )
                    fused[n_proto + sample_idx, int(proto_idx)] = blended
                    fused[int(proto_idx), n_proto + sample_idx] = blended
                    stats.sample_identity_pairs += 1

    stats.avg_local_calls_per_sample = float(stats.local_calls / max(1, n_samples))
    return fused, stats
