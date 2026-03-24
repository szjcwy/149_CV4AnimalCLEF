from typing import Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        # Weighted mean pooling as attention: focuses on more salient local regions
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1.0 / self.p)


def _extract_backbone_module(encoder: nn.Module) -> Optional[nn.Module]:
    if isinstance(encoder, nn.Sequential) and len(encoder) > 0:
        return encoder[0]
    if hasattr(encoder, 'hf'):
        return getattr(encoder, 'hf')
    return None


def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad = requires_grad


def _ensure_lazy_projection(encoder: nn.Module, input_size: int, device: str) -> None:
    """Run a dummy forward to trigger any lazily-created projection layers."""
    was_training = encoder.training
    encoder.to(device)
    encoder.eval()
    try:
        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_size, input_size, device=device)
            _ = encoder(dummy)
    except Exception as exc:
        print(f"_ensure_lazy_projection: dummy forward failed: {exc}")
    finally:
        if was_training:
            encoder.train()


def create_encoder_for_name(name: str, embedding_dim: int = 256, device: str = 'cpu', gem_p: float = 1.0):
    if name in ['SalamanderID2025','SeaTurtleID2022']:
        backbone = timm.create_model('hf-hub:BVRA/MegaDescriptor-L-384', pretrained=True, num_classes=0, global_pool='avg')
        backbone_out = backbone.num_features
        encoder = nn.Sequential(
            backbone,
            nn.Linear(backbone_out, embedding_dim),
        )
        return encoder.to(device), 384
    elif name in [ 'LynxID2025', 'TexasHornedLizards']:
        hf_model = AutoModel.from_pretrained('conservationxlabs/miewid-msv3', trust_remote_code=True)

        class HFEncoder(nn.Module):
            def __init__(self, hf_model, embedding_dim, p=3.0):
                super().__init__()
                self.hf = hf_model
                self._embedding_dim = embedding_dim
                self.proj = None
                self.p = nn.Parameter(torch.ones(1) * p)

            def forward(self, x):
                outputs = self.hf(x)
                if isinstance(outputs, torch.Tensor):
                    out = outputs
                elif hasattr(outputs, 'pooler_output') and getattr(outputs, 'pooler_output') is not None:
                    out = outputs.pooler_output
                elif hasattr(outputs, 'last_hidden_state') and getattr(outputs, 'last_hidden_state') is not None:
                    out = outputs.last_hidden_state
                elif isinstance(outputs, (list, tuple)) and len(outputs) > 0:
                    out = outputs[0]
                else:
                    raise RuntimeError('HF model returned an unexpected output structure')

                if out.dim() > 2:
                    pool_dims = tuple(range(2, out.dim()))
                    if self.p.item() > 1.0:
                        out = (out.clamp(min=1e-6).pow(self.p).mean(dim=pool_dims)).pow(1.0 / self.p)
                    else:
                        out = out.mean(dim=pool_dims)

                feat_dim = out.shape[1]
                if self.proj is None:
                    self.proj = nn.Linear(feat_dim, self._embedding_dim).to(out.device)
                out = self.proj(out)
                return out

        encoder = HFEncoder(hf_model, embedding_dim, p=gem_p)
        return encoder.to(device), 512
    else:
        backbone = timm.create_model('resnet50', pretrained=True, num_classes=0, global_pool='avg')
        backbone_out = backbone.num_features
        encoder = nn.Sequential(
            backbone,
            nn.Linear(backbone_out, embedding_dim),
        )
        return encoder.to(device), 224

__all__ = [
    'GeM',
    'create_encoder_for_name',
    '_extract_backbone_module',
    '_set_requires_grad',
    '_ensure_lazy_projection',
]
