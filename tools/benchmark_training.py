"""Bounded GPU timing probe; never saves or resumes training checkpoints."""

import argparse
import json
import logging
import os
import random
import statistics
import threading
import time
from pathlib import Path

import numpy as np
import torch

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.data import make_data_loader
from maskrcnn_benchmark.engine.validation import validation_miou
from maskrcnn_benchmark.modeling.detector import build_detection_model
from maskrcnn_benchmark.solver import make_optimizer, make_lr_scheduler
from maskrcnn_benchmark.utils.checkpoint import DetectronCheckpointer


class TimedValidationLoader(object):
    def __init__(self, loader, seconds, limit, report):
        self.loader = loader
        self.dataset = loader.dataset
        self.seconds = seconds
        self.limit = limit
        self.report = report

    def __iter__(self):
        start = time.perf_counter()
        count = 0
        for batch in self.loader:
            yield batch
            torch.cuda.synchronize()
            count += 1
            elapsed = time.perf_counter() - start
            self.report['validation'] = dict(images=count, seconds=elapsed,
                                             seconds_per_image=elapsed / count)
            print('VALIDATION {}'.format(self.report['validation']), flush=True)
            if count >= self.limit or elapsed >= self.seconds:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--phase-seconds', type=float, default=120)
    parser.add_argument('--hard-timeout', type=float, default=600)
    args = parser.parse_args()
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'starting', 'training_steps': []}

    def save():
        report_path.write_text(json.dumps(report, indent=2))

    def timeout():
        report['status'] = 'hard_timeout'
        save()
        print('Hard benchmark deadline reached', flush=True)
        os._exit(124)

    watchdog = threading.Timer(args.hard_timeout, timeout)
    watchdog.daemon = True
    watchdog.start()
    logging.basicConfig(level=logging.WARNING)
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    try:
        cfg.merge_from_file(args.config_file)
        cfg.defrost()
        cfg.SOLVER.MAX_ITER = 30
        cfg.DATALOADER.NUM_WORKERS = 0
        cfg.TEST.IMS_PER_BATCH = 1
        cfg.freeze()
        report['gpu'] = torch.cuda.get_device_name(0)
        report['batch_size'] = cfg.SOLVER.IMS_PER_BATCH
        report['torch'] = torch.__version__
        report['status'] = 'building_model'
        save()
        print('Building model on {}'.format(report['gpu']), flush=True)
        model = build_detection_model(cfg).to('cuda')
        DetectronCheckpointer(cfg, model).load(cfg.MODEL.WEIGHT)
        optimizer = make_optimizer(cfg, model)
        scheduler = make_lr_scheduler(cfg, optimizer)
        train_loader = make_data_loader(cfg, is_train=True)
        validation_loader = make_data_loader(cfg, is_train=False)[0]
        report['training_images'] = len(train_loader.dataset)
        report['validation_images'] = len(validation_loader.dataset)
        model.train()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        phase_start = time.perf_counter()
        report['status'] = 'training'
        save()
        last = phase_start
        for step, (images, targets, _) in enumerate(train_loader, 1):
            images = images.to('cuda')
            targets = [target.to('cuda') for target in targets]
            optimizer.zero_grad()
            losses = model(images, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite training loss at step {}'.format(step))
            loss.backward()
            gradients_finite = torch.stack([
                torch.isfinite(parameter.grad).all() for parameter in model.parameters()
                if parameter.grad is not None
            ]).all().item()
            if not gradients_finite:
                raise RuntimeError('Non-finite gradient at step {}'.format(step))
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            now = time.perf_counter()
            sample = dict(step=step, seconds=now - last, loss=loss.item())
            report['training_steps'].append(sample)
            report['peak_gpu_memory_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
            save()
            print('TRAIN {}'.format(sample), flush=True)
            last = now
            if now - phase_start >= args.phase_seconds:
                break
        samples = report['training_steps']
        # Exclude first step's CUDA initialization/autotuning from steady timing.
        measured = samples[1:] if len(samples) > 1 else samples
        report['training_seconds_per_iteration'] = statistics.mean(x['seconds'] for x in measured)
        report['training_timing_samples'] = len(measured)
        report['status'] = 'validation'
        save()
        timed_loader = TimedValidationLoader(validation_loader, args.phase_seconds, 30, report)
        try:
            report['validation_miou'] = validation_miou(cfg, model, timed_loader, 'cuda')
        except ValueError as error:
            # A bounded timing sample intentionally does not cover the full split.
            if str(error) != 'Validation must cover the entire nonempty dataset':
                raise
        report['status'] = 'complete'
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = '{}: {}'.format(type(error).__name__, error)
        raise
    finally:
        watchdog.cancel()
        save()


if __name__ == '__main__':
    main()
