"""Prepare, benchmark, or run the explicitly budgeted single-GPU IH-10K study.

No long run starts without --mode train and an explicit --plan JSON file.
"""
import argparse
import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import statistics
import time

from utils.study_allocator import configure_allocator

# This must precede torch/model imports. Late changes after CUDA initialization
# cannot repair an allocator that is already using expandable VMM segments.
ALLOCATOR_CONFIGURATION = configure_allocator(os.environ)

import numpy as np
import torch

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.data import make_data_loader
from maskrcnn_benchmark.engine.study_runtime import (
    atomic_save, grouped_metrics, paired_loader, restore_rng, rng_state, StepRecovery,
    seed_all, select_checkpoints,
)
from maskrcnn_benchmark.engine.trainer import _check_finite, NonFiniteError
from maskrcnn_benchmark.engine.validation import validation_miou
from maskrcnn_benchmark.modeling.detector import build_detection_model
from maskrcnn_benchmark.solver import make_lr_scheduler, make_optimizer
from maskrcnn_benchmark.utils.c2_model_loading import load_c2_format
from maskrcnn_benchmark.utils.model_serialization import load_state_dict


TEMPLATE = 'configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_resume39000.yaml'
VARIANTS = {'baseline': (False, 1., 1.), 'combined': (True, 1.25, .75),
            'weighting_only': (True, 1., 1.), 'balance_only': (False, 1.25, .75)}


def digest(path):
    value = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(str(temporary), str(path))


def configure(variant, batch, updates, lr, milestones, warmup, root, box_loss=None):
    if box_loss is not None and box_loss not in ('iou', 'giou', 'linear_iou'):
        raise ValueError('Unknown FCOS box regression loss')
    cfg.merge_from_file(TEMPLATE)
    if box_loss is not None:
        cfg.MODEL.FCOS.LOC_LOSS_TYPE = box_loss
    weighted, ce, lovasz = VARIANTS[variant]
    cfg.MODEL.WEIGHT = ''  # No legacy auto-resume/checkpointer is used here.
    cfg.AIParsing.CE_WEIGHTS_FILE = str(root / 'annotations/train_ce_weights.json') if weighted else ''
    cfg.AIParsing.CE_MULTIPLIER = ce
    cfg.AIParsing.LOVASZ_MULTIPLIER = lovasz
    cfg.SOLVER.IMS_PER_BATCH = batch
    cfg.SOLVER.MAX_ITER = updates
    cfg.SOLVER.BASE_LR = lr
    cfg.SOLVER.STEPS = tuple(milestones)
    cfg.SOLVER.WARMUP_ITERS = warmup
    cfg.SOLVER.WARMUP_METHOD = 'linear'
    cfg.SOLVER.EARLY_STOPPING.ENABLED = False
    cfg.SOLVER.TEST_PERIOD = 0
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.TEST.IMS_PER_BATCH = 1
    cfg.OUTPUT_DIR = ''
    os.environ['AIPARSING_INCLUSIVE_ROOT'] = str(root.resolve())


def ensure_initialization(path, backbone, seed):
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['seed'] != seed or saved['backbone_sha256'] != digest(backbone):
            raise ValueError('Existing initialization does not match seed/backbone')
        return saved
    seed_all(seed)
    model = build_detection_model(cfg)
    pretrained = load_c2_format(cfg, str(backbone))['model']
    state = model.state_dict()
    mapping = {}
    for name in state:
        matches = [key for key in pretrained if name.endswith(key)]
        if matches:
            mapping[name] = max(matches, key=len)
    missing = [name for name in state if name.startswith('backbone.body.') and name not in mapping]
    if any(not name.endswith(('.running_mean', '.running_var')) for name in missing):
        raise ValueError('Pretrained backbone mapping is incomplete')
    if any(not name.startswith('backbone.body.') for name in mapping):
        raise ValueError('Pretrained artifact unexpectedly initializes task heads')
    load_state_dict(model, pretrained)
    saved = dict(model=model.state_dict(), iteration=0, seed=seed,
                 backbone_sha256=digest(backbone), rng=rng_state())
    atomic_save(saved, path)
    return saved


def data_preflight(root):
    train = json.loads((root / 'annotations/train.json').read_text())
    val = json.loads((root / 'annotations/val.json').read_text())
    weights = json.loads((root / 'annotations/train_ce_weights.json').read_text())
    names = train['categories'][0]['parsing']
    if names != val['categories'][0]['parsing'] or names != weights['names']:
        raise ValueError('Training, validation, and weight metadata disagree')
    if len(train['images']) != 7388 or len(val['images']) != 1055:
        raise ValueError('Unexpected split sizes')
    if set(i['file_name'] for i in train['images']) & set(i['file_name'] for i in val['images']):
        raise ValueError('Train and validation filenames overlap')
    return names, weights


def take_step(model, optimizer, scheduler, batch, iteration, max_grad_norm=None):
    images, targets, ids = batch
    images = images.to('cuda')
    targets = [target.to('cuda') for target in targets]
    optimizer.zero_grad(set_to_none=True)
    losses = model(images, targets)
    total = sum(losses.values())
    _check_finite(list(losses.items()) + [('total', total)], 'loss', iteration, 'cuda')
    total.backward()
    _check_finite([(name, p.grad) for name, p in model.named_parameters() if p.grad is not None],
                  'gradients', iteration, 'cuda')
    parameters = [p for p in model.parameters() if p.grad is not None]
    gradient_norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(p.grad.detach()) for p in parameters]))
    _check_finite([('global_norm', gradient_norm)], 'gradient norm', iteration, 'cuda')
    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
    lr_used = optimizer.param_groups[0]['lr']
    optimizer.step()
    scheduler.step()
    # Retire all device work while this step's tensors are still alive, before
    # checkpoint copies or the next iteration can reuse their allocations.
    if parameters[0].is_cuda:
        torch.cuda.synchronize(parameters[0].device)
    return dict(losses={k: float(v.detach()) for k, v in losses.items()},
                lr_used=lr_used, gradient_norm=float(gradient_norm),
                raw_parsing={k: float(v) for k, v in model.ParsingHead.loss_evaluator.last_components.items()},
                image_indices=[int(i) for i in ids], input_shape=list(images.tensors.shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=['prepare', 'benchmark', 'train', 'select'])
    parser.add_argument('--variant', choices=list(VARIANTS), default='combined')
    parser.add_argument('--dataset-root', type=Path, default=Path('InclusiveHuman-10K-aiparsing'))
    parser.add_argument('--backbone', type=Path, default=Path('/home/arya/.torch/models/R-50.pkl'))
    parser.add_argument('--initialization', type=Path, default=Path('checkpoints/fresh_study_seed103/initial_model.pth'))
    parser.add_argument('--seed', type=int, default=103)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--warmup-steps', type=int, default=5)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--miopen-find-mode', choices=['2', '5'], default='2')
    parser.add_argument('--box-loss', choices=['iou', 'giou', 'linear_iou'],
                        help='Disposable benchmarks only; training reads box_loss from its plan')
    parser.add_argument('--convolution-backend', choices=['miopen', 'aten'],
                        help='Benchmarks only; training reads convolution_backend from its plan')
    parser.add_argument('--gpu-stream', choices=['default', 'dedicated'],
                        help='Benchmarks only; training reads gpu_stream from its plan')
    parser.add_argument('--report', type=Path, default=Path('.runtime/fresh-benchmark.json'))
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--baseline-history', type=Path)
    parser.add_argument('--candidate-history', type=Path)
    args = parser.parse_args()
    if args.mode != 'select':
        print('Study allocator:', ALLOCATOR_CONFIGURATION['effective'], flush=True)
    logging.basicConfig(level=logging.WARNING)
    # C2 loader installs its own logger; keep benchmark logs readable.
    logging.getLogger('maskrcnn_benchmark.utils.c2_model_loading').setLevel(logging.WARNING)
    if args.mode == 'select':
        if not args.baseline_history or not args.candidate_history:
            parser.error('Selection requires both histories')
        a = json.loads(args.baseline_history.read_text())
        b = json.loads(args.candidate_history.read_text())
        if a['comparison'] != b['comparison']:
            raise ValueError('Histories do not share the same recipe/initialization')
        if a['variant'] != 'baseline' or b['variant'] == 'baseline':
            raise ValueError('Supply unchanged baseline and intervention histories')
        if a['completed_updates'] != a['plan']['updates'] or b['completed_updates'] != b['plan']['updates']:
            raise ValueError('Both runs must complete their matched budget before selection')
        write_json(select_checkpoints(a['evaluations'], b['evaluations']), args.report)
        return
    plan = None
    if args.mode == 'train':
        if not args.plan or not args.output:
            parser.error('Long training requires an explicit --plan and --output')
        if args.box_loss is not None:
            parser.error('Training box loss must be recorded in the plan, not a CLI override')
        if args.convolution_backend is not None:
            parser.error('Training convolution backend must be recorded in the plan, not a CLI override')
        if args.gpu_stream is not None:
            parser.error('Training GPU stream must be recorded in the plan, not a CLI override')
        plan = json.loads(args.plan.read_text())
        if plan.get('retired') or plan.get('stem_backend', 'gpu') != 'gpu':
            raise ValueError('Retired CPU-stem diagnostic plan; use a current convolution-backend plan')
        args.convolution_backend = plan.get('convolution_backend', 'miopen')
        args.gpu_stream = plan.get('gpu_stream', 'default')
        if args.gpu_stream not in ('default', 'dedicated'):
            raise ValueError('gpu_stream must be default or dedicated')
        args.box_loss = plan.get('box_loss')
        if not isinstance(plan.get('trace_numerics', False), bool):
            raise ValueError('trace_numerics must be a boolean')
        gradient_limit = plan.get('max_grad_norm')
        if gradient_limit is not None and (isinstance(gradient_limit, bool) or
                not isinstance(gradient_limit, (float, int)) or
                not math.isfinite(gradient_limit) or gradient_limit <= 0):
            raise ValueError('max_grad_norm must be finite and positive, or null')
        required = ['seed', 'batch_size', 'updates', 'lr', 'milestones', 'warmup_updates',
                    'evaluation_updates', 'checkpoint_period', 'deadline', 'miopen_find_mode']
        if any(k not in plan for k in required):
            raise ValueError('Incomplete training plan')
        args.seed, args.batch_size, args.lr = plan['seed'], plan['batch_size'], plan['lr']
        args.miopen_find_mode = str(plan['miopen_find_mode'])
        if args.miopen_find_mode not in ('2', '5'):
            raise ValueError('Study find mode must be explicitly 2 or 5')
        updates = plan['updates']
        evaluations = plan['evaluation_updates']
        deadline = datetime.datetime.fromisoformat(plan['deadline'])
        if deadline.tzinfo is None:
            raise ValueError('Deadline must include an explicit timezone')
        if (not evaluations or evaluations != sorted(set(evaluations)) or
                evaluations[-1] != updates or any(i <= 0 or i > updates for i in evaluations) or
                plan['milestones'] != sorted(set(plan['milestones'])) or
                any(i <= 0 or i >= updates for i in plan['milestones']) or
                not 0 <= plan['warmup_updates'] < updates or plan['checkpoint_period'] <= 0):
            raise ValueError('Invalid matched training/evaluation schedule')
    else:
        args.convolution_backend = args.convolution_backend or 'miopen'
        args.gpu_stream = args.gpu_stream or 'default'
        updates = args.steps + args.warmup_steps
    from maskrcnn_benchmark.engine.study_runtime import configure_convolution_backend
    configure_convolution_backend(args.convolution_backend)
    print('Convolution backend:', args.convolution_backend,
          '(MIOpen enabled: %s)' % torch.backends.cudnn.enabled, flush=True)
    if args.batch_size <= 0 or updates <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('Invalid training dimensions/LR')
    root = args.dataset_root.resolve()
    os.environ['MIOPEN_FIND_MODE'] = args.miopen_find_mode
    names, weights_record = data_preflight(root)
    configure(args.variant, args.batch_size, updates, args.lr,
              plan['milestones'] if plan else [], plan['warmup_updates'] if plan else 0, root,
              box_loss=args.box_loss)
    initial = ensure_initialization(args.initialization, args.backbone, args.seed)
    if args.mode == 'prepare':
        print('Shared initial checkpoint:', args.initialization, flush=True)
        return
    from maskrcnn_benchmark.engine.study_runtime import configure_gpu_stream
    execution_stream = configure_gpu_stream(args.gpu_stream)
    print('GPU stream:', args.gpu_stream, flush=True)
    initialization_hash = digest(args.initialization)
    provenance = dict(plan=plan, variant=args.variant, initialization_sha256=initialization_hash,
                      seed=args.seed, config=cfg.dump(), weights_record=weights_record,
                      annotation_sha256={s: digest(root / ('annotations/%s.json' % s)) for s in ['train', 'val']},
                      torch=torch.__version__, hip=torch.version.hip, gpu=torch.cuda.get_device_name(0),
                      miopen_find_mode=args.miopen_find_mode)
    provenance['allocator_configuration'] = ALLOCATOR_CONFIGURATION
    provenance['memory_caching_environment'] = {
        key: os.environ.get(key) for key in (
            'PYTORCH_NO_CUDA_MEMORY_CACHING', 'PYTORCH_NO_HIP_MEMORY_CACHING')}
    provenance['trace_numerics'] = plan.get('trace_numerics', False) if plan else False
    provenance['convolution_backend'] = args.convolution_backend
    provenance['miopen_enabled'] = torch.backends.cudnn.enabled
    provenance['gpu_stream'] = args.gpu_stream
    provenance['synchronize_updates'] = True
    from models.ops import _C as model_ops
    from maskrcnn_benchmark import _C as benchmark_ops
    provenance['native_operator_sha256'] = {
        'models': digest(model_ops.__file__), 'benchmark': digest(benchmark_ops.__file__)}
    provenance['native_source_sha256'] = {
        str(path): digest(path) for base in ('models/ops/csrc', 'maskrcnn_benchmark/csrc')
        for path in sorted(Path(base).rglob('*')) if path.is_file()}
    provenance['allocator_effective'] = ALLOCATOR_CONFIGURATION['effective']
    provenance['allocator_runtime_settings'] = torch.cuda.memory._snapshot().get('allocator_settings', {})
    if provenance['allocator_runtime_settings'].get('expandable_segments', False):
        raise RuntimeError('Study allocator was initialized before the safe startup configuration')
    provenance['source_sha256'] = {str(path): digest(path) for base in ['maskrcnn_benchmark', 'models', 'utils']
                                  for path in sorted(Path(base).rglob('*.py')) if 'build' not in path.parts}
    provenance['runner_sha256'] = digest(__file__)
    provenance['template_sha256'] = digest(TEMPLATE)
    comparison = {k: v for k, v in provenance.items()
                  if k not in ('variant', 'config', 'allocator_configuration')}
    model = build_detection_model(cfg).cuda()
    model.load_state_dict(initial['model'], strict=True)
    optimizer = make_optimizer(cfg, model)
    scheduler = make_lr_scheduler(cfg, optimizer)
    completed = 0
    resume = None
    history = dict(plan=plan, variant=args.variant, initialization_sha256=initialization_hash,
                   comparison=comparison, completed_updates=0, evaluations=[])
    if args.mode == 'train':
        output = args.output.resolve()
        if args.resume:
            resume = torch.load(output / 'latest.pth', map_location='cpu', weights_only=False)
            # Accept the exact previous runner and trace pair. This migration
            # only stops validation hooks from retaining forward tensors.
            previous = dict(resume['provenance'])
            expected = {k: v for k, v in provenance.items() if k != 'allocator_configuration'}
            previous.pop('allocator_configuration', None)
            legacy_runner = '43680386d1b353b1727085eee92db099f954e410e38b06478a888eff19a0e5ec'
            legacy_trace = '0cbcb26e65cf488a6ff78ee17adaa617fecd7710cd25e2f86e23b1ff35f2b87d'
            trace_path = 'maskrcnn_benchmark/engine/numerics_trace.py'
            if (previous.get('runner_sha256') == legacy_runner and
                    previous.get('source_sha256', {}).get(trace_path) == legacy_trace):
                previous['runner_sha256'] = expected['runner_sha256']
                previous['source_sha256'] = {**previous['source_sha256'],
                                             trace_path: expected['source_sha256'][trace_path]}
            if previous != expected:
                raise ValueError('Resume provenance differs from the saved run')
            model.load_state_dict(resume['model'], strict=True)
            optimizer.load_state_dict(resume['optimizer'])
            scheduler.load_state_dict(resume['scheduler'])
            completed = resume['iteration']
            if (output / 'history.json').exists():
                history = json.loads((output / 'history.json').read_text())
                history['comparison'] = comparison
                if any(r['iteration'] > completed for r in history['evaluations']):
                    raise ValueError('History is newer than resume checkpoint')
        elif output.exists() and any(output.iterdir()):
            raise ValueError('Fresh run requires an empty output directory; use --resume explicitly')
        output.mkdir(parents=True, exist_ok=True)
        # Do not let a mistaken second launch race a run's checkpoint writes.
        import fcntl
        run_lock = (output / '.run.lock').open('a')
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another process already owns this run directory')
        write_json(provenance, output / 'provenance.json')
    loader = paired_loader(make_data_loader(cfg, is_train=True), args.seed + 1, completed)
    iterator = iter(loader)
    restore_rng((resume or initial)['rng'])
    model.train()
    del initial, resume
    if args.mode == 'benchmark':
        times, records = [], []
        torch.cuda.reset_peak_memory_stats()
        for step in range(updates):
            torch.cuda.synchronize()
            start = time.perf_counter()
            batch = next(iterator)
            data_seconds = time.perf_counter() - start
            record = take_step(model, optimizer, scheduler, batch, step + 1)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if step >= args.warmup_steps:
                times.append(elapsed)
            records.append(dict(iteration=step + 1, seconds=elapsed, data_seconds=data_seconds,
                                compute_seconds=elapsed - data_seconds, **record))
            print('Benchmark %s batch=%d update=%d seconds=%.3f' %
                  (args.variant, args.batch_size, step + 1, elapsed), flush=True)
        if not times:
            raise ValueError('Benchmark must contain measured updates')
        write_json(dict(provenance=provenance, warmup_updates=args.warmup_steps,
                        measured_updates=len(times), seconds_per_update_mean=statistics.mean(times),
                        seconds_per_update_median=statistics.median(times),
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                        note='Disposable optimizer updates; trained weights are not saved',
                        records=records), args.report)
        return
    from maskrcnn_benchmark.engine.numerics_trace import PassiveTrace
    trace = PassiveTrace(model) if plan.get('trace_numerics', False) else None
    stopping = [False]
    def request_stop(signum, frame):
        stopping[0] = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def save(iteration):
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), iteration=iteration,
                     rng=rng_state(), provenance=provenance)
        atomic_save(state, output / 'latest.pth')
        return state

    def evaluate(iteration):
        state = save(iteration)  # Completed updates survive validation failure.
        checkpoint = output / ('model_%07d.pth' % iteration)
        atomic_save(state, checkpoint)
        before = rng_state()
        try:
            val = make_data_loader(cfg, is_train=False)[0]
            matrix_path = output / ('validation_%07d.confusion.npy' % iteration)
            validation_miou(cfg, model, val, 'cuda', str(matrix_path))
            metrics = grouped_metrics(np.load(matrix_path), names)
        finally:
            restore_rng(before)
        row = dict(iteration=iteration, checkpoint=str(checkpoint), metrics=metrics)
        write_json(row, output / ('validation_%07d.json' % iteration))
        history['evaluations'].append(row)
        history['completed_updates'] = iteration
        write_json(history, output / 'history.json')
        print('Validation:', json.dumps(row), flush=True)

    if completed in evaluations and not any(r['iteration'] == completed for r in history['evaluations']):
        evaluate(completed)
    with (output / 'updates.jsonl').open('a') as log:
        for iteration in range(completed + 1, updates + 1):
            if stopping[0] or time.time() >= deadline.timestamp():
                save(iteration - 1)
                history['completed_updates'] = iteration - 1
                write_json(history, output / 'history.json')
                print('Stopped before next update (signal or study cutoff)', flush=True)
                break
            start = time.perf_counter()
            if trace is not None:
                trace.records.clear()
            try:
                with StepRecovery(model):
                    batch = next(iterator)
                    forward_rng = rng_state()
                    record = take_step(model, optimizer, scheduler, batch, iteration,
                                       max_grad_norm=plan.get('max_grad_norm'))
            except NonFiniteError as error:
                if trace is not None:
                    try:
                        trace.dump(output)
                    except Exception as trace_error:
                        write_json(dict(error=str(trace_error)), output / 'trace_error.json')
                    finally:
                        trace.close()
                tensors = list(model.state_dict().values()) + [
                    value for state in optimizer.state.values() for value in state.values()
                    if torch.is_tensor(value)]
                finite_state = all(bool(torch.isfinite(value).all()) for value in tensors)
                if finite_state:
                    save(iteration - 1)
                else:
                    # Keep invalid model values for diagnosis, never as latest.
                    atomic_save(dict(model=model.state_dict(), iteration=iteration - 1,
                                     provenance=provenance, invalid_state=True),
                                output / 'nonfinite_model.pth')
                # Retain the exact transformed batch, not just its dataset ID.
                atomic_save(dict(batch=batch, iteration=iteration, rng=forward_rng),
                            output / 'failure_batch.pth')
                atomic_save(getattr(error, 'cpu_tensors', {}), output / 'failure_values.pth')
                history['completed_updates'] = iteration - 1
                write_json(history, output / 'history.json')
                write_json(dict(error=str(error), failed_iteration=iteration,
                                last_completed_update=iteration - 1,
                                recovery_checkpoint_saved=finite_state,
                                numerical_diagnostics=getattr(error, 'diagnostics', {}),
                                image_indices=[int(i) for i in batch[2]],
                                image_filenames=[loader.dataset.get_img_info(int(i))['file_name']
                                                 for i in batch[2]]), output / 'failure.json')
                print('Numerical failure: saved diagnostics; recovery checkpoint saved:', finite_state, flush=True)
                raise
            if trace is not None:
                trace.records.clear()
            record.update(iteration=iteration, lr=optimizer.param_groups[0]['lr'],
                          seconds=time.perf_counter() - start)
            log.write(json.dumps(record) + '\n')
            log.flush()
            history['completed_updates'] = iteration
            if iteration % 20 == 0:
                print('Training', iteration, json.dumps(record), flush=True)
            if iteration in evaluations and not stopping[0] and time.time() < deadline.timestamp():
                evaluate(iteration)
            if iteration == 1 or iteration % plan['checkpoint_period'] == 0 or stopping[0] or iteration == updates:
                save(iteration)
                write_json(history, output / 'history.json')
            if stopping[0]:
                print('Stopped safely after update', iteration, flush=True)
                break
    if trace is not None:
        trace.close()


if __name__ == '__main__':
    main()
