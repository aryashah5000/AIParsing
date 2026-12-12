"""Continue the validated candidate with preserved optimizer, LR and RNG.

Separate exploratory continuation; never edits the matched-study runner/artifacts.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import time

# Imports the proven training primitives and pins allocator before torch import.
from tools import run_fresh_study as study
from tools.continuation_policy import PlateauPolicy
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=Path('checkpoints/fresh_study_seed103/no_cache_combined/model_0060000.pth'))
    parser.add_argument('--output', type=Path, default=Path('checkpoints/fresh_study_seed103/combined_continuation'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-updates', type=int, default=100000)
    parser.add_argument('--eval-period', type=int, default=2000)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--min-delta', type=float, default=.001)
    parser.add_argument('--deadline', default='2026-11-20T08:00:00-05:00')
    parser.add_argument('--smoke-updates', type=int, default=0,
                        help='Disposable bounded continuation; no validation or result claims')
    args = parser.parse_args()
    deadline = datetime.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or args.eval_period < 1 or args.smoke_updates < 0:
        parser.error('Use timezone-aware deadline, positive evaluation period and nonnegative smoke budget')
    output = args.output.resolve()
    if not args.resume and output.exists() and any(output.iterdir()):
        parser.error('Output must be unused; --resume explicitly loads its latest checkpoint')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parent = torch.load(args.parent, map_location='cpu', weights_only=False)
    source = parent['provenance']
    if source['variant'] != 'combined' or parent['iteration'] != 60000:
        raise ValueError('Expected the validated combined 60k parent')
    if args.max_updates <= parent['iteration']:
        parser.error('Maximum must exceed the parent iteration')
    for field in ('source_sha256', 'native_source_sha256'):
        for path, digest in source[field].items():
            if study.digest(path) != digest:
                raise ValueError('Parent source changed: ' + path)
    if study.digest(study.__file__) != source['runner_sha256']:
        raise ValueError('Parent study runner changed')
    if study.digest(study.TEMPLATE) != source['template_sha256']:
        raise ValueError('Parent template changed')
    from utils.study_allocator import restore_memory_caching_environment
    restore_memory_caching_environment(os.environ, source['memory_caching_environment'],
                                      gpu_initialized=torch.cuda.is_initialized())
    os.environ['MIOPEN_FIND_MODE'] = source['miopen_find_mode']
    from maskrcnn_benchmark.engine.study_runtime import configure_convolution_backend, configure_gpu_stream
    configure_convolution_backend(source['convolution_backend'])
    stream = configure_gpu_stream(source['gpu_stream'])
    from models.ops import _C as model_ops
    from maskrcnn_benchmark import _C as benchmark_ops
    for key, module in (('models', model_ops), ('benchmark', benchmark_ops)):
        if study.digest(module.__file__) != source['native_operator_sha256'][key]:
            raise ValueError('Native operator binary changed')
    study.cfg.merge_from_other_cfg(type(study.cfg).load_cfg(source['config']))
    study.cfg.SOLVER.MAX_ITER = args.max_updates
    study.cfg.DATALOADER.NUM_WORKERS = 0
    study.cfg.TEST.IMS_PER_BATCH = 1
    root = Path(study.cfg.AIParsing.CE_WEIGHTS_FILE).parent.parent
    os.environ['AIPARSING_INCLUSIVE_ROOT'] = str(root)
    names, weights = study.data_preflight(root)
    for split, digest in source['annotation_sha256'].items():
        if study.digest(root / ('annotations/' + split + '.json')) != digest:
            raise ValueError('Dataset annotations changed')
    if weights != source['weights_record']:
        raise ValueError('Weighting metadata changed')
    reference = json.loads(args.parent.with_name('validation_0060000.json').read_text())
    metrics = reference['metrics']['miou']
    policy = PlateauPolicy(metrics['disability'], metrics['common'], args.min_delta, args.patience)
    provenance = dict(parent_checkpoint=str(args.parent.resolve()), parent_sha256=study.digest(args.parent),
                      parent_provenance=source, runner_sha256=study.digest(__file__),
                      policy_sha256=study.digest(Path(__file__).with_name('continuation_policy.py')),
                      max_updates=args.max_updates, eval_period=args.eval_period,
                      patience=args.patience, min_delta=args.min_delta,
                      deadline=args.deadline, smoke_updates=args.smoke_updates,
                      metric='disability', common_floor=metrics['common'],
                      lr_policy='Preserve optimizer and scheduler without restart or additional decay',
                      scope='Exploratory continuation, not matched-control evidence')
    saved = parent
    history = dict(completed_updates=parent['iteration'], evaluations=[reference],
                   best_checkpoint=str(args.parent.resolve()), stop_reason=None,
                   provenance=provenance)
    if args.resume:
        saved = torch.load(output / 'latest.pth', map_location='cpu', weights_only=False)
        if saved['continuation_provenance'] != provenance:
            raise ValueError('Continuation resume provenance differs')
        history = saved['history']
        policy = PlateauPolicy.from_state(saved['plateau_policy'])
    model = study.build_detection_model(study.cfg).cuda()
    model.load_state_dict(saved['model'], strict=True)
    optimizer = study.make_optimizer(study.cfg, model)
    scheduler = study.make_lr_scheduler(study.cfg, optimizer)
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    completed, random_state = saved['iteration'], saved['rng']
    loader = study.paired_loader(study.make_data_loader(study.cfg, is_train=True), source['seed'] + 1, completed)
    iterator = iter(loader)
    study.restore_rng(random_state)
    del saved, parent, random_state
    from maskrcnn_benchmark.engine.numerics_trace import PassiveTrace
    trace = PassiveTrace(model)
    model.train()
    stopping = [False]
    def request_stop(signum, frame):
        stopping[0] = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def save(iteration, checkpoint=None):
        history['completed_updates'] = iteration
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), iteration=iteration, rng=study.rng_state(),
                     provenance=source, continuation_provenance=provenance,
                     plateau_policy=policy.state_dict(), history=history)
        study.atomic_save(state, output / 'latest.pth')
        if checkpoint is not None:
            study.atomic_save(state, checkpoint)
        study.write_json(history, output / 'history.json')

    def evaluate(iteration):
        checkpoint = output / ('model_%07d.pth' % iteration)
        save(iteration, checkpoint)
        before = study.rng_state()
        started = time.perf_counter()
        try:
            val = study.make_data_loader(study.cfg, is_train=False)[0]
            matrix = output / ('validation_%07d.confusion.npy' % iteration)
            study.validation_miou(study.cfg, model, val, 'cuda', str(matrix))
            result = study.grouped_metrics(np.load(matrix), names)
        finally:
            study.restore_rng(before)
        decision = policy.observe(result['miou']['disability'], result['miou']['common'])
        row = dict(iteration=iteration, checkpoint=str(checkpoint), metrics=result,
                   seconds=time.perf_counter() - started, decision=decision)
        if decision['new_best']:
            history['best_checkpoint'] = str(checkpoint)
        history['evaluations'].append(row)
        study.write_json(row, output / ('validation_%07d.json' % iteration))
        save(iteration)
        print('Validation:', json.dumps(row), flush=True)
        return decision['stop']

    study.write_json(provenance, output / 'provenance.json')
    print('Continuing from', completed, 'LR', optimizer.param_groups[0]['lr'],
          'common floor', policy.common_floor, 'deadline', args.deadline, flush=True)
    limit = min(args.max_updates, completed + args.smoke_updates) if args.smoke_updates else args.max_updates
    try:
        plateau = policy.stale >= policy.patience
        if (not args.smoke_updates and completed > 60000 and (completed - 60000) % args.eval_period == 0
                and not any(r['iteration'] == completed for r in history['evaluations'])):
            plateau = evaluate(completed)
        with (output / 'updates.jsonl').open('a') as log:
            for iteration in range(completed + 1, limit + 1):
                if plateau or stopping[0] or time.time() >= deadline.timestamp():
                    history['stop_reason'] = 'plateau' if plateau else ('signal' if stopping[0] else 'deadline')
                    break
                trace.records.clear()
                batch = None
                forward_rng = study.rng_state()
                started = time.perf_counter()
                try:
                    with study.StepRecovery(model):
                        batch = next(iterator)
                        forward_rng = study.rng_state()
                        record = study.take_step(model, optimizer, scheduler, batch, iteration,
                                                 max_grad_norm=source['plan']['max_grad_norm'])
                except study.NonFiniteError as error:
                    trace.dump(output)
                    study.atomic_save(dict(batch=batch, rng=forward_rng, iteration=iteration), output / 'failure_batch.pth')
                    study.atomic_save(getattr(error, 'cpu_tensors', {}), output / 'failure_values.pth')
                    history['stop_reason'] = 'numerical_failure'
                    study.write_json(dict(error=str(error), failed_iteration=iteration), output / 'failure.json')
                    raise
                completed = iteration
                record.update(iteration=iteration, seconds=time.perf_counter() - started,
                              lr=optimizer.param_groups[0]['lr'])
                log.write(json.dumps(record) + '\n')
                log.flush()
                trace.records.clear()
                if iteration % 20 == 0 or args.smoke_updates:
                    print('Training', iteration, json.dumps(record), flush=True)
                if (not args.smoke_updates and (iteration - 60000) % args.eval_period == 0
                        and not stopping[0] and time.time() < deadline.timestamp()):
                    plateau = evaluate(iteration)
                if iteration % 500 == 0:
                    save(iteration)
            else:
                history['stop_reason'] = 'smoke_complete' if args.smoke_updates else 'safety_ceiling'
    finally:
        trace.close()
        # Preserve the prior recovery checkpoint if a device failure corrupted state.
        tensors = list(model.state_dict().values()) + [v for s in optimizer.state.values()
                   for v in s.values() if torch.is_tensor(v)]
        if all(bool(torch.isfinite(v).all()) for v in tensors):
            save(completed)
        else:
            study.write_json(history, output / 'history.json')
            print('Nonfinite state: prior latest checkpoint preserved', flush=True)
    print('Stopped:', history['stop_reason'], 'update', completed,
          'best checkpoint', history['best_checkpoint'], flush=True)


if __name__ == '__main__':
    main()
