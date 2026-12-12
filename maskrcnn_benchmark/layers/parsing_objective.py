"""Validated image-frequency weights for the parsing CE objective."""
import json
import math
from statistics import median

import torch


def frequency_weights(names, counts):
    if len(names) != len(counts) or len(set(names)) != len(names):
        raise ValueError('Class names and counts must have a unique aligned mapping')
    if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in counts):
        raise ValueError('Every class must have positive integer image support')
    disability = [i for i, name in enumerate(names)
                  if name in ('crutch', 'wheelchair') or name.endswith(('-pro', '-residual'))]
    if len(names) != 62 or len(disability) != 34 or names[0] != '_background_':
        raise ValueError('Expected the IH-10K 62-label / 34-disability taxonomy')
    middle = median(counts[i] for i in disability)
    weights = [1.0] * len(names)
    for i in disability:
        weights[i] = max(1.0, min(3.0, math.sqrt(middle / counts[i])))
    return weights


def load_frequency_weights(path, class_count):
    with open(path) as handle:
        record = json.load(handle)
    weights = frequency_weights(record['names'], record['image_counts'])
    if len(weights) != class_count or any(
        not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
        for a, b in zip(weights, record['weights'])
    ) or len(record['weights']) != len(weights):
        raise ValueError('Saved class weights disagree with mapping/counts/rule')
    return torch.tensor(weights, dtype=torch.float32)
