"""Small single-GPU study primitives: paired sample streams and resumable RNG."""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def configure_convolution_backend(backend):
    if backend not in ('miopen', 'aten'):
        raise ValueError('convolution_backend must be miopen or aten')
    # PyTorch uses this switch for MIOpen on ROCm as well. Keep it in effect
    # through backward; forward-only scopes do not protect backward execution.
    torch.backends.cudnn.enabled = backend == 'miopen'


def configure_gpu_stream(mode):
    if mode not in ('default', 'dedicated'):
        raise ValueError('gpu_stream must be default or dedicated')
    stream = torch.cuda.Stream() if mode == 'dedicated' else torch.cuda.default_stream()
    torch.cuda.set_stream(stream)
    return stream


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


class StepRecovery:
    """Roll back forward-only changes when a guard rejects an optimizer update.

    NonFiniteError is raised only before optimizer.step(), so parameters and
    optimizer/scheduler state still represent the last completed update.
    BatchNorm buffers and augmentation/sampling RNG may already have changed.
    """
    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.rng = rng_state()
        self.buffers = {name: value.detach().clone() for name, value in self.model.named_buffers()}
        return self

    def __exit__(self, kind, error, traceback):
        from maskrcnn_benchmark.engine.trainer import NonFiniteError
        if isinstance(error, NonFiniteError):
            with torch.no_grad():
                for name, value in self.model.named_buffers():
                    value.copy_(self.buffers[name])
            restore_rng(self.rng)
        return False


class RemainingBatches:
    """Replay only sampler indices, not old images/augmentations, on resume."""
    def __init__(self, batches, completed):
        self.batches, self.completed = batches, completed

    def __iter__(self):
        for index, batch in enumerate(self.batches):
            if index >= self.completed:
                yield batch

    def __len__(self):
        return max(0, len(self.batches) - self.completed)


def paired_loader(loader, seed, completed=0):
    if loader.num_workers != 0:
        raise ValueError('Exact study continuation currently requires zero workers')
    # The legacy factory returns an iteration sampler wrapping the grouped
    # batch sampler. Keep its batching semantics, but isolate its random stream.
    loader.batch_sampler.batch_sampler.sampler.generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(
        loader.dataset, batch_sampler=RemainingBatches(loader.batch_sampler, completed),
        collate_fn=loader.collate_fn, num_workers=0,
        generator=torch.Generator().manual_seed(seed + 1))


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    os.replace(str(temporary), str(path))


def grouped_metrics(histogram, names):
    if histogram.shape != (len(names), len(names)):
        raise ValueError('Confusion matrix and taxonomy disagree')
    diagonal = histogram.diagonal()
    union = histogram.sum(0) + histogram.sum(1) - diagonal
    iou = np.divide(diagonal, union, out=np.full(len(names), np.nan), where=union > 0)
    disability = [i for i, n in enumerate(names)
                  if n in ('crutch', 'wheelchair') or n.endswith(('-pro', '-residual'))]
    common = [i for i in range(1, len(names)) if i not in disability]
    if len(names) != 62 or len(disability) != 34 or len(common) != 27:
        raise ValueError('Expected IH-10K taxonomy')
    groups = dict(overall=list(range(len(names))), common=common, disability=disability,
                  prosthesis=[i for i, n in enumerate(names) if n.endswith('-pro')],
                  residual=[i for i, n in enumerate(names) if n.endswith('-residual')],
                  aids=[i for i, n in enumerate(names) if n in ('crutch', 'wheelchair')])
    return dict(miou={group: (float(np.nanmean(iou[indices])) if np.any(union[indices] > 0) else None)
                      for group, indices in groups.items()},
                observed_classes={group: [names[i] for i in indices if union[i] > 0]
                                  for group, indices in groups.items()},
                per_class_iou={n: float(x) if np.isfinite(x) else None for n, x in zip(names, iou)})


def select_checkpoints(baseline, candidate):
    """Baseline's best disability result fixes the candidate's common floor."""
    if not baseline or not candidate:
        raise ValueError('Both completed validation histories are required')
    if [r['iteration'] for r in baseline] != [r['iteration'] for r in candidate]:
        raise ValueError('Validation opportunities must match')
    reference = max(baseline, key=lambda r: (r['metrics']['miou']['disability'], -r['iteration']))
    floor = reference['metrics']['miou']['common']
    feasible = [r for r in candidate if r['metrics']['miou']['common'] >= floor]
    chosen = max(feasible, key=lambda r: (r['metrics']['miou']['disability'], -r['iteration'])) if feasible else None
    return dict(baseline=reference, candidate=chosen, common_floor=floor,
                candidate_feasibility=[dict(iteration=r['iteration'],
                                           feasible=r['metrics']['miou']['common'] >= floor)
                                       for r in candidate],
                success=chosen is not None and chosen['metrics']['miou']['disability'] > reference['metrics']['miou']['disability'])
