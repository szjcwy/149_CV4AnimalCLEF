from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


ORIENTATION_CODEBOOK = {
    "unknown": 0,
    "": 0,
    "left": 1,
    "right": 2,
    "front": 3,
    "back": 4,
}


def orientation_to_id(text: str) -> int:
    return int(ORIENTATION_CODEBOOK.get(str(text or "").strip().lower(), 0))


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        hidden = max(dim, int(round(dim * mlp_ratio)))
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(query)
        kv = self.norm_kv(key_value)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        out = query + attn_out
        out = out + self.mlp(out)
        return out


class LynxPairMatchNet(nn.Module):
    def __init__(
        self,
        backbone_name: str = "conservationxlabs/miewid-msv3",
        hidden_dim: int = 384,
        pair_hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.0,
        orientation_vocab_size: int = 5,
        use_orientation_token: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone_name)
        self.backbone = AutoModel.from_pretrained(self.backbone_name, trust_remote_code=True)
        self.hidden_dim = int(hidden_dim)
        self.use_orientation_token = bool(use_orientation_token)
        self.orientation_embed = (
            nn.Embedding(int(max(1, orientation_vocab_size)), int(hidden_dim))
            if self.use_orientation_token
            else None
        )
        self.token_proj: Optional[nn.Linear] = None
        self.desc_proj: Optional[nn.Linear] = None
        self.cross_block_a: Optional[CrossAttentionBlock] = None
        self.cross_block_b: Optional[CrossAttentionBlock] = None
        self.pair_head: Optional[nn.Sequential] = None
        self.descriptor_head: Optional[nn.Sequential] = None
        self.dropout = float(dropout)
        self.pair_hidden_dim = int(pair_hidden_dim)
        self.num_heads = int(num_heads)

    def _ensure_lazy_modules(self, token_dim: int, device: torch.device) -> None:
        if self.token_proj is None:
            self.token_proj = nn.Linear(int(token_dim), int(self.hidden_dim)).to(device)
        if self.desc_proj is None:
            self.desc_proj = nn.Linear(int(self.hidden_dim) * 3, int(self.hidden_dim)).to(device)
        if self.cross_block_a is None:
            self.cross_block_a = CrossAttentionBlock(int(self.hidden_dim), num_heads=int(self.num_heads), dropout=float(self.dropout)).to(device)
        if self.cross_block_b is None:
            self.cross_block_b = CrossAttentionBlock(int(self.hidden_dim), num_heads=int(self.num_heads), dropout=float(self.dropout)).to(device)
        if self.descriptor_head is None:
            self.descriptor_head = nn.Sequential(
                nn.LayerNorm(int(self.hidden_dim)),
                nn.Linear(int(self.hidden_dim), int(self.hidden_dim)),
                nn.GELU(),
                nn.Dropout(float(self.dropout)),
            ).to(device)
        if self.pair_head is None:
            pair_in = int(self.hidden_dim) * 9
            self.pair_head = nn.Sequential(
                nn.LayerNorm(pair_in),
                nn.Linear(pair_in, int(self.pair_hidden_dim)),
                nn.GELU(),
                nn.Dropout(float(self.dropout)),
                nn.Linear(int(self.pair_hidden_dim), int(self.pair_hidden_dim // 2)),
                nn.GELU(),
                nn.Dropout(float(self.dropout)),
                nn.Linear(int(self.pair_hidden_dim // 2), 1),
            ).to(device)

    def _extract_token_grid(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "backbone") and hasattr(self.backbone.backbone, "forward_features"):
            feat_map = self.backbone.backbone.forward_features(x)
            if isinstance(feat_map, torch.Tensor) and feat_map.ndim == 4:
                feat_map = feat_map.flatten(2).transpose(1, 2)
                self._ensure_lazy_modules(int(feat_map.shape[-1]), x.device)
                return self.token_proj(feat_map)
        outputs = self.backbone(x)
        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            tokens = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)) and len(outputs) > 0:
            tokens = outputs[0]
        elif isinstance(outputs, torch.Tensor):
            tokens = outputs
        else:
            raise RuntimeError("Unsupported backbone output structure")
        if tokens.ndim == 2:
            tokens = tokens[:, None, :]
        elif tokens.ndim == 4:
            tokens = tokens.flatten(2).transpose(1, 2)
        if tokens.ndim != 3:
            raise RuntimeError(f"Expected [B, N, C] tokens, got shape={tuple(tokens.shape)}")
        if tokens.shape[1] > 1:
            side = int(round(math.sqrt(float(tokens.shape[1] - 1))))
            if side * side == int(tokens.shape[1] - 1):
                tokens = tokens[:, 1:, :]
        self._ensure_lazy_modules(int(tokens.shape[-1]), x.device)
        return self.token_proj(tokens)

    @staticmethod
    def _foreground_mask(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        rgb = x
        rgb = (rgb - rgb.amin(dim=(-2, -1), keepdim=True)) / (rgb.amax(dim=(-2, -1), keepdim=True) - rgb.amin(dim=(-2, -1), keepdim=True) + 1e-6)
        luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        fg = ((rgb.amax(dim=1, keepdim=True) > 0.08) | (luma > 0.05)).to(x.dtype)
        return F.avg_pool2d(fg, kernel_size=9, stride=1, padding=4).clamp(0.0, 1.0)

    def _extract_flank_crop(self, x: torch.Tensor) -> torch.Tensor:
        mask = self._foreground_mask(x)
        out = []
        h = int(x.shape[-2])
        w = int(x.shape[-1])
        for idx in range(int(x.shape[0])):
            coords = torch.nonzero(mask[idx, 0] > 0.08, as_tuple=False)
            if coords.numel() <= 0:
                crop = x[idx : idx + 1]
            else:
                y0 = int(coords[:, 0].min().item())
                y1 = int(coords[:, 0].max().item()) + 1
                x0 = int(coords[:, 1].min().item())
                x1 = int(coords[:, 1].max().item()) + 1
                box_h = max(1, y1 - y0)
                box_w = max(1, x1 - x0)
                cy0 = y0 + int(round(0.18 * box_h))
                cy1 = y0 + int(round(0.82 * box_h))
                cx0 = x0 + int(round(0.16 * box_w))
                cx1 = x0 + int(round(0.84 * box_w))
                if cy1 <= cy0:
                    cy0, cy1 = y0, y1
                if cx1 <= cx0:
                    cx0, cx1 = x0, x1
                crop = x[idx : idx + 1, :, cy0:cy1, cx0:cx1]
                crop_mask = mask[idx : idx + 1, :, cy0:cy1, cx0:cx1]
                crop = crop * (0.35 + 0.65 * crop_mask)
            out.append(F.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False))
        return torch.cat(out, dim=0)

    @staticmethod
    def _pool_tokens(tokens: torch.Tensor) -> torch.Tensor:
        mean_pool = tokens.mean(dim=1)
        max_pool = tokens.max(dim=1).values
        return 0.5 * (mean_pool + max_pool)

    def _encode_view(self, x: torch.Tensor, orientation_ids: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        global_tokens = self._extract_token_grid(x)
        flank_tokens = self._extract_token_grid(self._extract_flank_crop(x))
        if self.use_orientation_token and self.orientation_embed is not None and orientation_ids is not None:
            orient = self.orientation_embed(orientation_ids).unsqueeze(1)
            global_tokens = global_tokens + orient
            flank_tokens = flank_tokens + orient
        global_pool = self._pool_tokens(global_tokens)
        flank_pool = self._pool_tokens(flank_tokens)
        combined = torch.cat([global_pool, flank_pool, 0.5 * (global_pool + flank_pool)], dim=1)
        desc = self.desc_proj(combined)
        desc = self.descriptor_head(desc)
        return {
            "global_tokens": global_tokens,
            "flank_tokens": flank_tokens,
            "descriptor": F.normalize(desc, dim=1),
            "global_pool": global_pool,
            "flank_pool": flank_pool,
        }

    def encode_images(self, x: torch.Tensor, orientation_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._encode_view(x, orientation_ids=orientation_ids)["descriptor"]

    def forward(
        self,
        image_a: torch.Tensor,
        image_b: torch.Tensor,
        orientation_a: Optional[torch.Tensor] = None,
        orientation_b: Optional[torch.Tensor] = None,
        return_debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        view_a = self._encode_view(image_a, orientation_ids=orientation_a)
        view_b = self._encode_view(image_b, orientation_ids=orientation_b)
        cross_a = self.cross_block_a(view_a["global_tokens"], view_b["global_tokens"])
        cross_b = self.cross_block_b(view_b["global_tokens"], view_a["global_tokens"])
        cross_a_pool = self._pool_tokens(cross_a)
        cross_b_pool = self._pool_tokens(cross_b)
        desc_a = view_a["descriptor"]
        desc_b = view_b["descriptor"]
        pair_feat = torch.cat(
            [
                desc_a,
                desc_b,
                desc_a - desc_b,
                (desc_a - desc_b).abs(),
                desc_a * desc_b,
                cross_a_pool,
                cross_b_pool,
                (cross_a_pool - cross_b_pool).abs(),
                cross_a_pool * cross_b_pool,
            ],
            dim=1,
        )
        logits = self.pair_head(pair_feat).squeeze(1)
        out = {
            "logits": logits,
            "score": torch.sigmoid(logits),
            "desc_a": desc_a,
            "desc_b": desc_b,
            "cosine": torch.sum(desc_a * desc_b, dim=1),
        }
        if return_debug:
            out.update(
                {
                    "global_pool_a": view_a["global_pool"],
                    "global_pool_b": view_b["global_pool"],
                    "flank_pool_a": view_a["flank_pool"],
                    "flank_pool_b": view_b["flank_pool"],
                    "cross_pool_a": cross_a_pool,
                    "cross_pool_b": cross_b_pool,
                }
            )
        return out
