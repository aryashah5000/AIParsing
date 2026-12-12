"""Check repeated frozen inference on fixed validation IDs, without training.

Run with PYTHONPATH=. and AIPARSING_INCLUSIVE_ROOT pointing to converted data.
Hashes establish repeatability on this runtime, not cross-platform parity.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.data import make_data_loader
from maskrcnn_benchmark.data.collate_batch import BatchCollator
from maskrcnn_benchmark.modeling.detector import build_detection_model
from maskrcnn_benchmark.modeling.roi_heads.parsing_head.inference import iter_parsing_results


def fingerprint(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        assert np.isfinite(value).all(), 'Nonfinite inference values'
        flat = value.reshape(-1)
        samples = flat[np.linspace(0, len(flat) - 1, min(64, len(flat)), dtype=int)] if len(flat) else flat
        return dict(shape=list(value.shape), dtype=str(value.dtype),
                    sha256=hashlib.sha256(value.tobytes()).hexdigest(), samples=samples.tolist())
    if isinstance(value, (list, tuple)):
        return [fingerprint(v) for v in value]
    if isinstance(value, dict):
        return {k: fingerprint(v) for k, v in value.items()}
    raise TypeError(type(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--image-ids', nargs='+', type=int, default=[8, 23, 46, 49])
    parser.add_argument('--passes', type=int, default=3)
    args = parser.parse_args()
    if args.passes < 2:
        parser.error('At least two passes are required')
    random.seed(103)
    np.random.seed(103)
    torch.manual_seed(103)
    cfg.merge_from_file(args.config_file)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.TEST.IMS_PER_BATCH = 1
    model = build_detection_model(cfg)
    saved = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(saved['model'], strict=True)
    del saved
    model.to(cfg.MODEL.DEVICE).eval()
    dataset = make_data_loader(cfg, is_train=False)[0].dataset
    indices = {image_id: dataset.ids.index(image_id) for image_id in args.image_ids}
    collate = BatchCollator(cfg.DATALOADER.SIZE_DIVISIBILITY)
    trace = {}

    def hook(name):
        def capture(module, inputs, output):
            trace[name] = fingerprint(output)
        return capture

    handles = [module.register_forward_hook(hook(name)) for name, module in (
        ('backbone', model.backbone),
        ('roi_align', model.ParsingHead.Head.pooler),
        ('parsing_logits', model.ParsingHead.Output),
    )]
    report = dict(torch=torch.__version__, hip=torch.version.hip,
                  device=torch.cuda.get_device_name(), seed=103,
                  image_ids=args.image_ids, passes=[],
                  scope='Fixed validation sample only; no Windows reference available')
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    reference = {}
    mismatches = []
    try:
        with torch.no_grad():
            for repeat in range(args.passes):
                results = {}
                # Reverse alternate passes to expose input-shape/history effects.
                order = args.image_ids if repeat % 2 == 0 else list(reversed(args.image_ids))
                for image_id in order:
                    trace.clear()
                    images, _, _ = collate([dataset[indices[image_id]]])
                    trace['input'] = fingerprint(images.tensors)
                    output = model(images.to(cfg.MODEL.DEVICE))
                    info = dataset.get_img_info(indices[image_id])
                    prediction = np.zeros((info['height'], info['width']), dtype=np.uint8)
                    if output and len(output[0]):
                        boxes = output[0].to('cpu').resize((info['width'], info['height']))
                        trace['boxes'] = fingerprint(boxes.bbox)
                        trace['scores'] = fingerprint(boxes.get_field('scores'))
                        scores = np.asarray(boxes.get_field('parsing_scores'))
                        order_scores = scores.argsort()
                        boxes = boxes[order_scores[scores[order_scores] >= cfg.AIParsing.SEMSEG_SCORE_THRESH]]
                        if len(boxes):
                            probabilities = boxes.get_field('parsing')
                            if torch.is_tensor(probabilities):
                                probabilities = probabilities.numpy()
                            for part in iter_parsing_results(probabilities, boxes):
                                np.copyto(prediction, part, where=part > 0)
                    trace['prediction'] = fingerprint(prediction)
                    if repeat == 0:
                        Image.fromarray(prediction).save(str(destination.parent / ('prediction_%06d.png' % image_id)))
                    snapshot = dict(trace)
                    results[str(image_id)] = snapshot
                    if repeat == 0:
                        reference[image_id] = snapshot
                    elif snapshot != reference[image_id]:
                        mismatches.append(dict(pass_index=repeat, image_id=image_id,
                                               stages=[k for k in set(snapshot) | set(reference[image_id])
                                                       if snapshot.get(k) != reference[image_id].get(k)]))
                    print('Pass {} image {} complete'.format(repeat + 1, image_id), flush=True)
                report['passes'].append(results)
    finally:
        for handle in handles:
            handle.remove()
    report['mismatches'] = mismatches
    report['bitwise_repeatable'] = not mismatches
    destination.write_text(json.dumps(report, indent=2))
    print('Bitwise repeatable:', report['bitwise_repeatable'], flush=True)
    if mismatches:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
