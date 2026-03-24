import json
import os
from typing import List, Sequence

import numpy as np


def eps_to_similarity_threshold(eps: float) -> float:
    # Keep eps semantics from previous DBSCAN-like config and map to cosine-sim threshold.
    return float(np.clip(1.0 - float(eps), 0.0, 1.0))


def parse_float_list(value: str) -> List[float]:
    if not value:
        return []
    parts = [v.strip() for v in value.split(',') if v.strip()]
    parsed: List[float] = []
    for p in parts:
        try:
            parsed.append(float(p))
        except ValueError:
            continue
    return parsed


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, frozenset)):
        return sorted(_json_safe(v) for v in value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if hasattr(value, '__dict__') and not isinstance(value, type):
        return _json_safe(vars(value))
    return value


def dump_training_args(args, output_dir: str, dataset_name: str, input_size: int, lr_defaults: Sequence[float], eps_defaults: Sequence[float]) -> str:
    payload = _json_safe(vars(args).copy())
    payload.update({
        'dataset_name': dataset_name,
        'input_size': int(input_size),
        'lr_defaults': [float(v) for v in lr_defaults],
        'eps_defaults': [float(v) for v in eps_defaults],
    })
    dump_path = os.path.join(output_dir, f'argsdump_{dataset_name}.json')
    with open(dump_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
    return dump_path


def select_eval_eps_triplet(eps_values: Sequence[float]) -> List[float]:
    """Pick three eval eps at 1/4, 2/4, 3/4 positions of sorted candidates."""
    if not eps_values:
        return []
    vals = sorted(float(v) for v in eps_values)
    n = len(vals)
    if n <= 3:
        return vals

    raw_indices = [
        int(round((n - 1) * 0.25)),
        int(round((n - 1) * 0.50)),
        int(round((n - 1) * 0.75)),
    ]
    picked_idx: List[int] = []
    for idx in raw_indices:
        idx = max(0, min(n - 1, idx))
        if idx not in picked_idx:
            picked_idx.append(idx)

    target = min(3, n)
    if len(picked_idx) < target:
        center = (n - 1) / 2.0
        remaining = [i for i in range(n) if i not in picked_idx]
        remaining.sort(key=lambda i: (abs(i - center), i))
        for idx in remaining:
            picked_idx.append(idx)
            if len(picked_idx) >= target:
                break

    picked_idx.sort()
    return [vals[i] for i in picked_idx]


def relabel_negatives(labels: Sequence[int]) -> np.ndarray:
    return np.array(labels, dtype=int)


__all__ = [
    'eps_to_similarity_threshold',
    'parse_float_list',
    'select_eval_eps_triplet',
    '_json_safe',
    'dump_training_args',
    'relabel_negatives',
]
