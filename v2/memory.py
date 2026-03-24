from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F


class PrototypeMemory:
	def __init__(
		self,
		active_labels: Sequence[int],
		embedding_dim: int,
		momentum: float,
		device: str,
	):
		uniq = sorted(set(int(x) for x in active_labels if int(x) >= 0))
		if not uniq:
			raise ValueError('PrototypeMemory requires at least one active label')
		self.active_labels = torch.tensor(uniq, dtype=torch.long, device=device)
		self.momentum = float(momentum)
		self.device = device
		self.slot_by_label: Dict[int, int] = {int(lbl): i for i, lbl in enumerate(uniq)}
		self.prototypes = torch.zeros((len(uniq), embedding_dim), dtype=torch.float32, device=device)
		self.initialized = torch.zeros((len(uniq),), dtype=torch.bool, device=device)

	def clone(self) -> 'PrototypeMemory':
		cp = PrototypeMemory(self.active_labels.tolist(), self.prototypes.shape[1], self.momentum, self.device)
		cp.prototypes = self.prototypes.clone()
		cp.initialized = self.initialized.clone()
		return cp

	def state_dict(self) -> dict:
		return {
			'active_labels': self.active_labels.detach().cpu().clone(),
			'prototypes': self.prototypes.detach().cpu().clone(),
			'initialized': self.initialized.detach().cpu().clone(),
			'momentum': self.momentum,
		}

	@classmethod
	def from_state_dict(cls, state: dict, device: str) -> 'PrototypeMemory':
		active_labels = state['active_labels'].tolist()
		prototypes = state['prototypes']
		momentum = float(state.get('momentum', 0.95))
		pm = cls(
			active_labels=active_labels,
			embedding_dim=int(prototypes.shape[1]),
			momentum=momentum,
			device=device,
		)
		pm.prototypes = prototypes.to(device)
		pm.initialized = state['initialized'].to(device).bool()
		return pm

	@torch.no_grad()
	def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
		features = F.normalize(features.detach(), dim=1)
		labels = labels.detach().long()
		unique = torch.unique(labels)
		for label in unique.tolist():
			slot = self.slot_by_label.get(int(label))
			if slot is None:
				continue
			mask = labels == int(label)
			if not torch.any(mask):
				continue
			batch_proto = features[mask].mean(dim=0)
			batch_proto = batch_proto / (batch_proto.norm() + 1e-12)
			if self.initialized[slot]:
				mixed = self.momentum * self.prototypes[slot] + (1.0 - self.momentum) * batch_proto
				self.prototypes[slot] = mixed / (mixed.norm() + 1e-12)
			else:
				self.prototypes[slot] = batch_proto
				self.initialized[slot] = True

	def logits(self, features: torch.Tensor, temperature: float) -> Tuple[torch.Tensor, torch.Tensor]:
		valid_mask = self.initialized
		if not torch.any(valid_mask):
			raise RuntimeError('PrototypeMemory has no initialized prototypes yet')
		proto = self.prototypes[valid_mask]
		labels = self.active_labels[valid_mask]
		feats = F.normalize(features, dim=1)
		logits = torch.matmul(feats, proto.t()) / temperature
		return logits, labels

	def normalized_prototypes(self) -> Tuple[torch.Tensor, torch.Tensor]:
		valid_mask = self.initialized
		proto = self.prototypes[valid_mask]
		labels = self.active_labels[valid_mask]
		return proto, labels


__all__ = ['PrototypeMemory']
