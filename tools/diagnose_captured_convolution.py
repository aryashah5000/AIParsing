"""Replay a captured frozen stem; reject mathematically impossible outputs.

Recorded mode is a deterministic failing trace check. GPU mode tests the live
convolution repeatedly, without asserting that an isolated pass fixes training.
"""
import argparse
import json
import os
from pathlib import Path
import time

from utils.study_allocator import configure_allocator
configure_allocator(os.environ)

import torch
from torch.nn import functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--mode', choices=['recorded', 'gpu'], required=True)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    capture = torch.load(args.capture, map_location='cpu', weights_only=False)
    if capture['name'] != 'backbone.body.stem.conv1' or capture['module_type'] != 'Conv2d':
        raise ValueError('This minimized harness expects the frozen 7x7 stem convolution')
    x, weight = capture['inputs'][0], capture['state']['weight']
    assert tuple(weight.shape[1:]) == (3, 7, 7)
    torch.set_num_threads(4)
    reference = F.conv2d(x, weight, stride=2, padding=3)
    bound = float(x.abs().max().double() * weight.double().abs().sum((1, 2, 3)).max())
    bound = bound * 1.0001 + 1e-4
    report = dict(capture=str(args.capture), mode=args.mode, bound=bound,
                  input_absmax=float(x.abs().max()), weight_absmax=float(weight.abs().max()),
                  cpu_absmax=float(reference.abs().max()), checks=[])
    started = time.perf_counter()
    failed = False
    if args.mode == 'gpu':
        os.environ.setdefault('MIOPEN_FIND_MODE', '2')
        torch.cuda.set_stream(torch.cuda.Stream())
        x, weight = x.cuda(), weight.cuda()
    for repeat in range(args.repeats if args.mode == 'gpu' else 1):
        if args.mode == 'recorded':
            actual = capture['outputs'][0]
        else:
            actual = F.conv2d(x, weight, stride=2, padding=3).cpu()
        impossible = int((~torch.isfinite(actual) | (actual.abs() > bound)).sum())
        error = float((actual - reference).abs().max())
        passed = impossible == 0 and torch.allclose(actual, reference, rtol=1e-3, atol=2e-2)
        report['checks'].append(dict(repeat=repeat, impossible_values=impossible,
                                     absmax=float(actual.abs().max()), max_abs_error=error,
                                     passed=passed))
        if not passed:
            failed = True
            break
    report.update(passed=not failed, seconds=time.perf_counter() - started)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}, indent=2))
    print('Last check:', json.dumps(report['checks'][-1]))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
