"""Disposable bounded training with a frozen-stem lifetime/copy oracle.

Only changes diagnostic instrumentation. Never promotes diagnostic weights.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import sys

from tools import continue_candidate as continuation
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('checkpoints/fresh_study_seed103/combined_continuation'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--cache-mode', choices=['checkpoint', 'enabled'], default='checkpoint',
                        help='Diagnostic A/B only: explicitly override cache bypass in the disposable process')
    args = parser.parse_args()
    if not 1 <= args.updates <= 500:
        parser.error('Diagnostic budget must be 1–500 updates')
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.source / 'latest.pth', args.output / 'latest.pth')
    metadata = dict(diagnostic_only=True, source=str(args.source), updates=args.updates, cache_mode=args.cache_mode,
                    instrumentation='Immediate GPU clone; compare original/clone and GPU/CPU bounds after each step')
    (args.output / 'diagnostic_only.json').write_text(json.dumps(metadata, indent=2))
    original = continuation.study.take_step
    import utils.study_allocator as allocator
    original_restore = allocator.restore_memory_caching_environment
    def restore_for_probe(environment, record, gpu_initialized=False):
        original_restore(environment, record, gpu_initialized=gpu_initialized)
        if args.cache_mode == 'enabled':
            environment.pop('PYTORCH_NO_CUDA_MEMORY_CACHING', None)
            environment.pop('PYTORCH_NO_HIP_MEMORY_CACHING', None)
        metadata['effective_memory_caching_environment'] = {
            key: environment.get(key) for key in ('PYTORCH_NO_CUDA_MEMORY_CACHING', 'PYTORCH_NO_HIP_MEMORY_CACHING')}
        (args.output / 'diagnostic_only.json').write_text(json.dumps(metadata, indent=2))
    allocator.restore_memory_caching_environment = restore_for_probe
    hook, capture, checks = [], {}, []
    weight_sum = [None]

    def snapshot(module, inputs, outputs):
        capture['original'] = outputs.detach()
        capture['snapshot'] = outputs.detach().clone()

    def instrumented_step(model, optimizer, scheduler, batch, iteration, **kwargs):
        if not hook:
            stem = model.backbone.body.stem.conv1
            weight_sum[0] = float(stem.weight.detach().cpu().double().abs().sum((1, 2, 3)).max())
            hook.append(stem.register_forward_hook(snapshot))
        bound = float(np.abs(batch[0].tensors.numpy()).max()) * weight_sum[0] * 1.0001 + 1e-4
        try:
            result = original(model, optimizer, scheduler, batch, iteration, **kwargs)
        except Exception:
            if capture:
                continuation.study.atomic_save(dict(iteration=iteration, bound=bound,
                    original=capture['original'].cpu(), snapshot=capture['snapshot'].cpu(),
                    input=batch[0].tensors, weight=model.backbone.body.stem.conv1.weight.detach().cpu()),
                    args.output / 'stem_at_failure.pth')
            raise
        gpu_impossible = {key: int((~torch.isfinite(value) | (value.abs() > bound)).sum().item())
                          for key, value in capture.items()}
        cpu = {key: value.cpu() for key, value in capture.items()}
        arrays = {key: value.numpy() for key, value in cpu.items()}
        cpu_impossible = {key: int((~np.isfinite(value) | (np.abs(value) > bound)).sum())
                          for key, value in arrays.items()}
        changed = not np.array_equal(arrays['original'], arrays['snapshot'])
        passed = not changed and not any(gpu_impossible.values()) and not any(cpu_impossible.values())
        row = dict(iteration=iteration, bound=bound, gpu_impossible=gpu_impossible,
                   cpu_impossible=cpu_impossible, changed_after_snapshot=changed,
                   absmax={key: float(np.abs(value).max()) for key, value in arrays.items()}, passed=passed)
        checks.append(row)
        with (args.output / 'stem_checks.jsonl').open('a') as log:
            log.write(json.dumps(row) + '\n')
        if not passed:
            continuation.study.atomic_save(dict(iteration=iteration, bound=bound, **cpu,
                input=batch[0].tensors, weight=model.backbone.body.stem.conv1.weight.detach().cpu()),
                args.output / 'stem_oracle_failure.pth')
            raise RuntimeError('Frozen-stem lifetime/copy oracle failed: ' + json.dumps(row))
        capture.clear()
        if len(checks) % 20 == 0:
            print('Stem oracle passed', len(checks), 'updates', flush=True)
        if len(checks) >= args.updates:
            os.kill(os.getpid(), signal.SIGINT)
        return result

    continuation.study.take_step = instrumented_step
    sys.argv = ['continue_candidate.py', '--output', str(args.output), '--resume']
    try:
        continuation.main()
    finally:
        for handle in hook:
            handle.remove()
        continuation.study.take_step = original
        allocator.restore_memory_caching_environment = original_restore
        (args.output / 'oracle_summary.json').write_text(json.dumps(dict(
            diagnostic_only=True, checked_updates=len(checks), requested_updates=args.updates,
            budget_completed=len(checks) == args.updates,
            passed=bool(checks) and all(x['passed'] for x in checks)), indent=2))


if __name__ == '__main__':
    main()
