from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from kornia.geometry.transform import get_tps_transform, warp_image_tps


def _soft_argmax_2d(heatmaps: torch.Tensor) -> torch.Tensor:
    b, k, h, w = heatmaps.shape
    probs = torch.softmax(heatmaps.view(b, k, h * w), dim=-1).view(b, k, h, w)
    ys = torch.linspace(-1.0, 1.0, h, device=heatmaps.device, dtype=heatmaps.dtype).view(1, 1, h, 1)
    xs = torch.linspace(-1.0, 1.0, w, device=heatmaps.device, dtype=heatmaps.dtype).view(1, 1, 1, w)
    coord_y = torch.sum(probs * ys, dim=(2, 3))
    coord_x = torch.sum(probs * xs, dim=(2, 3))
    return torch.stack([coord_x, coord_y], dim=-1)


class SalamanderGeoAlign(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 256,
        num_landmarks: int = 6,
        backbone_name: str = "hf-hub:BVRA/MegaDescriptor-L-384",
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.embedding_dim = int(embedding_dim)
        self.num_landmarks = int(num_landmarks)
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool="")
        feature_dim = int(getattr(self.backbone, "num_features", 1536))
        self.landmark_head = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(feature_dim // 2, int(num_landmarks), kernel_size=1),
        )
        self.raw_proj = nn.Linear(feature_dim, int(embedding_dim))
        self.warp_proj = nn.Linear(feature_dim, int(embedding_dim))
        self.fuse_proj = nn.Sequential(
            nn.LayerNorm(int(embedding_dim) * 2),
            nn.Linear(int(embedding_dim) * 2, int(embedding_dim)),
            nn.GELU(),
        )
        self.raw_classifier = nn.Linear(int(embedding_dim), int(num_classes))
        self.warp_classifier = nn.Linear(int(embedding_dim), int(num_classes))
        self.fuse_classifier = nn.Linear(int(embedding_dim), int(num_classes))
        template = torch.tensor(
            [
                [-0.85, -0.10],
                [-0.45, -0.22],
                [-0.20, 0.18],
                [0.20, -0.18],
                [0.48, 0.20],
                [0.86, 0.10],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("template_points", template, persistent=False)

    @staticmethod
    def _to_bchw(feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim == 4 and feat.shape[1] == feat.shape[2] and feat.shape[-1] > feat.shape[1]:
            return feat.permute(0, 3, 1, 2).contiguous()
        if feat.ndim == 4 and feat.shape[1] > feat.shape[-1]:
            return feat
        raise RuntimeError(f"Unsupported backbone feature shape: {tuple(feat.shape)}")

    @staticmethod
    def _foreground_mask(x: torch.Tensor) -> torch.Tensor:
        rgb = x.float()
        rgb = (rgb - rgb.amin(dim=(-2, -1), keepdim=True)) / (rgb.amax(dim=(-2, -1), keepdim=True) - rgb.amin(dim=(-2, -1), keepdim=True) + 1e-6)
        luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        fg = ((rgb.max(dim=1, keepdim=True).values > 0.08) | (luma > 0.06)).to(rgb.dtype)
        return F.avg_pool2d(fg, kernel_size=7, stride=1, padding=3).clamp(0.0, 1.0)

    def _backbone_feat(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        feat = self._to_bchw(feat)
        return feat

    @staticmethod
    def _pool(feat: torch.Tensor) -> torch.Tensor:
        return 0.5 * (feat.mean(dim=(2, 3)) + feat.amax(dim=(2, 3)))

    def warp_from_landmarks(self, image: torch.Tensor, pred_points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = int(image.shape[0])
        template = self.template_points.unsqueeze(0).expand(batch, -1, -1)
        kernel_weights, affine_weights = get_tps_transform(template, pred_points)
        warped = warp_image_tps(image, template, kernel_weights, affine_weights, align_corners=False, padding_mode="zeros")
        return warped, template

    def forward(self, x: torch.Tensor, return_debug: bool = False) -> Dict[str, torch.Tensor]:
        feat_raw = self._backbone_feat(x)
        heatmaps = self.landmark_head(feat_raw)
        pred_points = _soft_argmax_2d(heatmaps)
        warped, template = self.warp_from_landmarks(x, pred_points)
        feat_warp = self._backbone_feat(warped)
        raw_embed = F.normalize(self.raw_proj(self._pool(feat_raw)), dim=1)
        warp_embed = F.normalize(self.warp_proj(self._pool(feat_warp)), dim=1)
        fused_embed = F.normalize(self.fuse_proj(torch.cat([raw_embed, warp_embed], dim=1)), dim=1)
        out = {
            "raw_embed": raw_embed,
            "warp_embed": warp_embed,
            "fused_embed": fused_embed,
            "raw_logits": self.raw_classifier(raw_embed),
            "warp_logits": self.warp_classifier(warp_embed),
            "fused_logits": self.fuse_classifier(fused_embed),
            "landmarks": pred_points,
            "heatmaps": heatmaps,
            "warped_image": warped,
            "template_points": template,
            "foreground_mask": self._foreground_mask(x),
        }
        if return_debug:
            out["raw_feature_map"] = feat_raw
            out["warp_feature_map"] = feat_warp
        return out
