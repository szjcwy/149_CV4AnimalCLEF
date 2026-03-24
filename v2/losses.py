import torch
import torch.nn.functional as F

from .memory import PrototypeMemory


def proto_nce_loss(
	features: torch.Tensor,
	labels: torch.Tensor,
	prototype_memory: PrototypeMemory,
	temperature: float,
) -> torch.Tensor:
	logits, proto_labels = prototype_memory.logits(features, temperature=temperature)
	label_to_col = {int(lbl): i for i, lbl in enumerate(proto_labels.tolist())}
	target_idx = [label_to_col.get(int(lbl), -1) for lbl in labels.tolist()]
	valid = torch.tensor([x >= 0 for x in target_idx], dtype=torch.bool, device=features.device)
	if not torch.any(valid):
		# Preserve graph shape while ignoring this batch when no matching prototype exists.
		return features.sum() * 0.0
	target = torch.tensor([x for x in target_idx if x >= 0], dtype=torch.long, device=features.device)
	return F.cross_entropy(logits[valid], target)


__all__ = ['proto_nce_loss']
