# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
import datetime
import logging
import os
import time

import torch
import torch.distributed as dist
from tqdm import tqdm

from maskrcnn_benchmark.utils.metric_logger import MetricLogger
from maskrcnn_benchmark.data import make_data_loader
from maskrcnn_benchmark.utils.comm import get_world_size, synchronize, is_pytorch_1_1_0_or_later
from maskrcnn_benchmark.engine.inference import inference
from maskrcnn_benchmark.engine.early_stopping import EarlyStopping
from maskrcnn_benchmark.engine.validation import validation_miou
from maskrcnn_benchmark.utils.comm import all_gather, is_main_process


class NonFiniteError(RuntimeError):
    """A failed pre-optimizer numerical guard."""


def _check_finite(named_tensors, kind, iteration, device):
    names, tensors = zip(*named_tensors) if named_tensors else ((), ())
    flags = torch.stack([torch.isfinite(tensor).all() for tensor in tensors]) if tensors else torch.ones(1, dtype=torch.bool, device=device)
    valid = flags.all().to(dtype=torch.int32)
    if get_world_size() > 1:
        # All ranks must stop together, before any subsequent DDP collective.
        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not valid.item():
        invalid = [name for name, finite in zip(names, flags.tolist()) if not finite]
        detail = ', '.join(invalid) if invalid else 'on another distributed rank'
        error = NonFiniteError('Non-finite {} at iteration {}: {}'.format(kind, iteration, detail))
        # Capture actual values before rollback or process teardown can clear a
        # transient backend fault. Never dismiss the GPU guard on disagreement.
        error.diagnostics = dict(kind=kind, iteration=iteration,
                                 gpu_invalid_names=invalid, local_cpu_values=[])
        error.cpu_tensors = {}
        for name, tensor in named_tensors:
            cpu = tensor.detach().cpu()
            finite = bool(torch.isfinite(cpu).all())
            scalar = cpu.item() if cpu.numel() == 1 else None
            if scalar is not None and (not finite or isinstance(scalar, complex)):
                scalar = str(scalar)
            error.diagnostics['local_cpu_values'].append(
                dict(name=name, finite=finite, shape=list(cpu.shape), scalar=scalar))
            if not finite and len(error.cpu_tensors) < 8:
                error.cpu_tensors[name] = cpu
        raise error


def reduce_loss_dict(loss_dict):
    """
    Reduce the loss dictionary from all processes so that process with rank
    0 has the averaged results. Returns a dict with the same fields as
    loss_dict, after reduction.
    """
    world_size = get_world_size()
    if world_size < 2:
        return loss_dict
    with torch.no_grad():
        loss_names = []
        all_losses = []
        for k in sorted(loss_dict.keys()):
            loss_names.append(k)
            all_losses.append(loss_dict[k])
        all_losses = torch.stack(all_losses, dim=0)
        dist.reduce(all_losses, dst=0)
        if dist.get_rank() == 0:
            # only main process gets accumulated, so only divide by
            # world_size in this case
            all_losses /= world_size
        reduced_losses = {k: v for k, v in zip(loss_names, all_losses)}
    return reduced_losses


def do_train(
    cfg,
    model,
    data_loader,
    data_loader_val,
    optimizer,
    scheduler,
    checkpointer,
    device,
    checkpoint_period,
    test_period,
    arguments,
):
    logger = logging.getLogger("maskrcnn_benchmark.trainer")
    logger.info("Start training")
    meters = MetricLogger(delimiter="  ")
    max_iter = len(data_loader)
    start_iter = arguments["iteration"]
    stopping = None
    if cfg.SOLVER.EARLY_STOPPING.ENABLED:
        if test_period <= 0 or data_loader_val is None:
            raise ValueError('Early stopping requires TEST_PERIOD > 0 and a validation loader')
        options = cfg.SOLVER.EARLY_STOPPING
        stopping = EarlyStopping(options.PATIENCE, options.MIN_DELTA,
                                 options.MIN_ITERATIONS, arguments.get('early_stopping'))
        if stopping.state_dict().get('stopped'):
            logger.info('Checkpoint already reached early stopping; no updates performed')
            return
    model.train()
    start_training_time = time.time()
    end = time.time()

    iou_types = ("bbox",)
    if cfg.MODEL.MASK_ON:
        iou_types = iou_types + ("segm",)
    if cfg.MODEL.KEYPOINT_ON:
        iou_types = iou_types + ("keypoints",)
    dataset_names = cfg.DATASETS.TEST

    pytorch_1_1_0_or_later = is_pytorch_1_1_0_or_later()
    for iteration, (images, targets, _) in enumerate(data_loader, start_iter):
        data_time = time.time() - end
        iteration = iteration + 1
        arguments["iteration"] = iteration

        # in pytorch >= 1.1.0, scheduler.step() should be run after optimizer.step()
        if not pytorch_1_1_0_or_later:
            scheduler.step()

        images = images.to(device)
        targets = [target.to(device) for target in targets]

        loss_dict = model(images, targets)

        losses = sum(loss for loss in loss_dict.values())
        _check_finite(list(loss_dict.items()) + [('total_loss', losses)], 'loss', iteration, device)

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = reduce_loss_dict(loss_dict)
        losses_reduced = sum(loss for loss in loss_dict_reduced.values())
        meters.update(loss=losses_reduced, **loss_dict_reduced)

        optimizer.zero_grad()
        losses.backward()
        _check_finite([(name, parameter.grad) for name, parameter in model.named_parameters()
                       if parameter.grad is not None], 'gradients', iteration, device)
        optimizer.step()

        if pytorch_1_1_0_or_later:
            scheduler.step()

        batch_time = time.time() - end
        end = time.time()
        meters.update(time=batch_time, data=data_time)

        eta_seconds = meters.time.global_avg * (max_iter - iteration)
        eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))

        if iteration % 20 == 0 or iteration == max_iter:
            logger.info(
                meters.delimiter.join(
                    [
                        "eta: {eta}",
                        "iter: {iter}",
                        "{meters}",
                        "lr: {lr:.6f}",
                        "max mem: {memory:.0f}",
                    ]
                ).format(
                    eta=eta_string,
                    iter=iteration,
                    meters=str(meters),
                    lr=optimizer.param_groups[0]["lr"],
                    memory=torch.cuda.max_memory_allocated() / 1024.0 / 1024.0,
                )
            )
        stop = False
        evaluated = False
        if stopping is not None and (iteration % test_period == 0 or iteration == max_iter):
            # Preserve completed updates even if validation fails to start.
            checkpointer.save("model_{:07d}".format(iteration), **arguments)
            # Evaluate the complete split once on rank zero. Unwrap DDP so other
            # ranks can wait without participating in forward collectives.
            result = None
            if is_main_process():
                try:
                    validation_model = model.module if hasattr(model, 'module') else model
                    score = validation_miou(cfg, validation_model, data_loader_val, device)
                    result = (score, None)
                except Exception as error:
                    result = (None, str(error))
            score, error = all_gather(result)[0]
            if error is not None:
                raise RuntimeError('Parsing validation failed: ' + error)
            improved, stop = stopping.update(
                score, iteration, tuple(group['lr'] for group in optimizer.param_groups)
            )
            arguments['early_stopping'] = stopping.state_dict()
            logger.info('Validation iter %d: mIoU=%.6f, best=%.6f, patience=%d/%d',
                        iteration, score, stopping.state_dict()['best_score'],
                        stopping.state_dict()['bad_evaluations'], stopping.patience)
            if improved:
                checkpointer.save('model_best', **arguments)
            evaluated = True
            end = time.time()
        elif stopping is None and data_loader_val is not None and test_period > 0 and iteration % test_period == 0 and iteration != 0:
            meters_val = MetricLogger(delimiter="  ")
            synchronize()
            _ = inference(  # The result can be used for additional logging, e. g. for TensorBoard
                model,
                # The method changes the segmentation mask format in a data loader,
                # so every time a new data loader is created:
                make_data_loader(cfg, is_train=False, is_distributed=(get_world_size() > 1), is_for_period=True),
                dataset_name="[Validation]",
                iou_types=iou_types,
                box_only=False if cfg.MODEL.MASK_ON else cfg.MODEL.RPN_ONLY,
                device=cfg.MODEL.DEVICE,
                expected_results=cfg.TEST.EXPECTED_RESULTS,
                expected_results_sigma_tol=cfg.TEST.EXPECTED_RESULTS_SIGMA_TOL,
                output_folder=None,
            )
            synchronize()
            model.train()
            with torch.no_grad():
                # Should be one image for each GPU:
                for iteration_val, (images_val, targets_val, _) in enumerate(tqdm(data_loader_val)):
                    images_val = images_val.to(device)
                    targets_val = [target.to(device) for target in targets_val]
                    loss_dict = model(images_val, targets_val)
                    losses = sum(loss for loss in loss_dict.values())
                    loss_dict_reduced = reduce_loss_dict(loss_dict)
                    losses_reduced = sum(loss for loss in loss_dict_reduced.values())
                    meters_val.update(loss=losses_reduced, **loss_dict_reduced)
            synchronize()
            logger.info(
                meters_val.delimiter.join(
                    [
                        "[Validation]: ",
                        "eta: {eta}",
                        "iter: {iter}",
                        "{meters}",
                        "lr: {lr:.6f}",
                        "max mem: {memory:.0f}",
                    ]
                ).format(
                    eta=eta_string,
                    iter=iteration,
                    meters=str(meters_val),
                    lr=optimizer.param_groups[0]["lr"],
                    memory=torch.cuda.max_memory_allocated() / 1024.0 / 1024.0,
                )
            )
        if evaluated or (checkpoint_period > 0 and iteration % checkpoint_period == 0):
            checkpointer.save("model_{:07d}".format(iteration), **arguments)
        if iteration == max_iter or stop:
            checkpointer.save("model_final", **arguments)
        if stop:
            logger.info('Early stopping at iteration %d; use model_best.pth for evaluation', iteration)
            break

    total_training_time = time.time() - start_training_time
    total_time_str = str(datetime.timedelta(seconds=total_training_time))
    logger.info(
        "Total training time: {} ({:.4f} s / it)".format(
            total_time_str, total_training_time / max(1, arguments['iteration'] - start_iter)
        )
    )
