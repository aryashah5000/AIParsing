"""Bounded, diagnostic-only continuation with passive in-process layer capture.

Never overwrites the source run. Its weights/history are not study results.
"""
import argparse
import json
import os
from pathlib import Path

ORIGINAL_ENVIRONMENT = {key: os.getenv(key) for key in (
    'PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_HIP_ALLOC_CONF',
    'MIOPEN_FIND_MODE', 'MIOPEN_FIND_ENFORCE', 'LD_LIBRARY_PATH', 'LD_PRELOAD',
    'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HSA_OVERRIDE_GFX_VERSION',
    'HSA_ENABLE_SDMA', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
    'PYTORCH_NO_CUDA_MEMORY_CACHING', 'PYTORCH_NO_HIP_MEMORY_CACHING')}

from tools.run_fresh_study import take_step, write_json, digest
import torch
from yacs.config import CfgNode
from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.data import make_data_loader
from maskrcnn_benchmark.engine.study_runtime import (
    paired_loader, restore_rng, rng_state, StepRecovery, atomic_save,
)
from maskrcnn_benchmark.engine.trainer import NonFiniteError
from maskrcnn_benchmark.modeling.detector import build_detection_model
from maskrcnn_benchmark.solver import make_optimizer, make_lr_scheduler


from maskrcnn_benchmark.engine.numerics_trace import PassiveTrace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dataset-root', type=Path, default=Path('InclusiveHuman-10K-aiparsing'))
    parser.add_argument('--updates', type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.updates <= 2000:
        parser.error('Diagnostic must be bounded to 1–2000 updates')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new, empty diagnostic output directory')
    source = args.run / 'latest.pth'
    saved = torch.load(source, map_location='cpu', weights_only=False)
    caching_environment = saved.get('provenance', {}).get('memory_caching_environment', {})
    from utils.study_allocator import restore_memory_caching_environment
    restore_memory_caching_environment(os.environ, caching_environment,
                                       gpu_initialized=torch.cuda.is_initialized())
    if saved['provenance'].get('stem_backend', 'gpu') != 'gpu':
        raise ValueError('Retired CPU-stem diagnostic checkpoint')
    from maskrcnn_benchmark.engine.study_runtime import configure_convolution_backend
    configure_convolution_backend(saved['provenance'].get('convolution_backend', 'miopen'))
    from maskrcnn_benchmark.engine.study_runtime import configure_gpu_stream
    execution_stream = configure_gpu_stream(saved['provenance'].get('gpu_stream', 'default'))
    cfg.merge_from_other_cfg(CfgNode.load_cfg(saved['provenance']['config']))
    os.environ['MIOPEN_FIND_MODE'] = saved['provenance']['miopen_find_mode']
    os.environ['AIPARSING_INCLUSIVE_ROOT'] = str(args.dataset_root.resolve())
    model = build_detection_model(cfg).cuda().train()
    model.load_state_dict(saved['model'], strict=True)
    optimizer, scheduler = make_optimizer(cfg, model), None
    scheduler = make_lr_scheduler(cfg, optimizer)
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    start = saved['iteration']
    max_grad_norm = saved['provenance']['plan'].get('max_grad_norm')
    loader = paired_loader(make_data_loader(cfg, is_train=True), saved['provenance']['seed'] + 1, start)
    iterator = iter(loader)
    restore_rng(saved['rng'])
    trace = PassiveTrace(model)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(dict(diagnostic_only=True, source_checkpoint=str(source.resolve()),
                    checkpoint_sha256=digest(source), start_iteration=start,
                    environment=ORIGINAL_ENVIRONMENT,
                    effective_memory_caching_environment={key: os.environ.get(key) for key in (
                        'PYTORCH_NO_CUDA_MEMORY_CACHING', 'PYTORCH_NO_HIP_MEMORY_CACHING')},
                    torch=torch.__version__, hip=torch.version.hip,
                    gpu=torch.cuda.get_device_name(0), architecture=torch.cuda.get_device_properties(0).gcnArchName,
                    allocator=torch.cuda.memory._snapshot().get('allocator_settings'),
                    matmul_precision=torch.get_float32_matmul_precision(),
                    cpu_threads=torch.get_num_threads()), args.output / 'runtime.json')
    del saved
    last = start
    try:
        with (args.output / 'updates.jsonl').open('w') as log:
            for iteration in range(start + 1, min(cfg.SOLVER.MAX_ITER, start + args.updates) + 1):
                trace.records.clear()
                try:
                    with StepRecovery(model):
                        batch = next(iterator)
                        forward_rng = rng_state()
                        record = take_step(model, optimizer, scheduler, batch, iteration,
                                           max_grad_norm=max_grad_norm)
                except NonFiniteError as error:
                    trace.dump(args.output)
                    atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     scheduler=scheduler.state_dict(), batch=batch, rng=forward_rng,
                                     iteration=iteration, diagnostic_only=True,
                                     diagnostic_code_sha256=digest(__file__)), args.output / 'failure.pth')
                    write_json(error.diagnostics, args.output / 'guard_values.json')
                    print('Captured numerical failure at', iteration, 'in', args.output, flush=True)
                    raise
                trace.records.clear()
                last = iteration
                log.write(json.dumps(dict(iteration=iteration, **record)) + '\n')
                log.flush()
                if iteration % 20 == 0:
                    print('Diagnostic update', iteration, flush=True)
    finally:
        for handle in trace.handles:
            handle.remove()
        write_json(dict(diagnostic_only=True, last_completed=last), args.output / 'status.json')
    print('Bounded diagnostic completed without a numerical failure:', last, flush=True)


if __name__ == '__main__':
    main()
