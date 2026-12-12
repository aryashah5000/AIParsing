"""Evaluate one explicit checkpoint without training or changing saved weights."""
import argparse
import inspect
import json
import os
import threading
import time
from pathlib import Path

import torch
import numpy as np

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.data import make_data_loader
from maskrcnn_benchmark.engine.validation import validation_miou
from maskrcnn_benchmark.modeling.detector import build_detection_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--compare-best')
    parser.add_argument('--inclusive-groups', action='store_true')
    args = parser.parse_args()
    # Study checkpoints include Python/NumPy RNG state. These are trusted local
    # artifacts; retain compatibility with the old Windows PyTorch API too.
    load_options = {'weights_only': False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    histogram_path = str(destination.with_suffix('.confusion.npy'))
    cfg.merge_from_file(args.config_file)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.TEST.IMS_PER_BATCH = 1
    saved = torch.load(args.checkpoint, map_location='cpu', **load_options)
    caching_environment = saved.get('provenance', {}).get('memory_caching_environment', {})
    from utils.study_allocator import restore_memory_caching_environment
    restore_memory_caching_environment(os.environ, caching_environment,
                                       gpu_initialized=torch.cuda.is_initialized())
    convolution_backend = saved.get('provenance', {}).get('convolution_backend')
    if convolution_backend is not None:
        from maskrcnn_benchmark.engine.study_runtime import configure_convolution_backend
        configure_convolution_backend(convolution_backend)
    gpu_stream = saved.get('provenance', {}).get('gpu_stream')
    if gpu_stream is not None:
        from maskrcnn_benchmark.engine.study_runtime import configure_gpu_stream
        execution_stream = configure_gpu_stream(gpu_stream)
    iteration = saved.get('iteration')
    model = build_detection_model(cfg)
    model.load_state_dict(saved['model'], strict=True)
    del saved
    model.to(cfg.MODEL.DEVICE)
    loader = make_data_loader(cfg, is_train=False)[0]
    start = time.perf_counter()
    progress = {'completed': 0, 'total': len(loader.dataset), 'current_image': None}
    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(45):
            print('Validation progress: {} elapsed_minutes={:.1f}'.format(
                progress, (time.perf_counter() - start) / 60), flush=True)

    class ProgressLoader(object):
        dataset = loader.dataset

        def __iter__(self):
            for batch in loader:
                progress['current_image'] = self.dataset.get_img_info(batch[2][0])['file_name']
                yield batch
                progress['completed'] += len(batch[2])
                if progress['completed'] % 25 == 0:
                    print('Validated {}/{}'.format(progress['completed'], progress['total']), flush=True)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    print('Validating iteration {} on {} images'.format(iteration, len(loader.dataset)), flush=True)
    try:
        score = validation_miou(cfg, model, ProgressLoader(), cfg.MODEL.DEVICE, histogram_path)
    finally:
        stopped.set()
        thread.join()
    report = dict(checkpoint=str(Path(args.checkpoint).resolve()), iteration=iteration,
                  images=progress['completed'], miou=score, seconds=time.perf_counter() - start,
                  metric='macro mIoU including background; zero-union classes omitted')
    report['convolution_backend'] = convolution_backend
    report['gpu_stream'] = gpu_stream
    report['memory_caching_environment'] = caching_environment
    report['confusion_matrix'] = histogram_path
    if args.inclusive_groups:
        names = loader.dataset.coco.loadCats(loader.dataset.coco.getCatIds())[0]['parsing']
        disability = [i for i, name in enumerate(names) if name in ('crutch', 'wheelchair')
                      or name.endswith('-pro') or name.endswith('-residual')]
        common = [i for i in range(1, len(names)) if i not in disability]
        if len(names) != 62 or len(common) != 27 or len(disability) != 34:
            raise ValueError('Taxonomy does not match IH-10K 27 common / 34 disability classes')
        hist = np.load(histogram_path)
        diagonal = hist.diagonal()
        union = hist.sum(0) + hist.sum(1) - diagonal
        ious = np.divide(diagonal, union, out=np.full(len(names), np.nan), where=union > 0)
        report['common_miou'] = float(np.nanmean(ious[common]))
        report['disability_miou'] = float(np.nanmean(ious[disability]))
        report['foreground_miou'] = float(np.nanmean(ious[1:]))
        report['common_classes'] = [names[i] for i in common]
        report['disability_classes'] = [names[i] for i in disability]
        report['per_class_iou'] = {name: float(value) if np.isfinite(value) else None
                                   for name, value in zip(names, ious)}
    if args.compare_best:
        best = torch.load(args.compare_best, map_location='cpu', **load_options)
        state = best.get('early_stopping', {})
        report['previous_best_iteration'] = best.get('iteration')
        report['previous_best_miou'] = state.get('best_score')
        if state.get('best_score') is not None:
            report['improves_previous_best'] = score > state['best_score']
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
