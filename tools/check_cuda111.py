"""Check GPU architecture support and the rebuilt CUDA operator binaries."""

import argparse
import json
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--with-data', action='store_true', help='Also run one real validation image through inference')
    args = parser.parse_args()
    start = time.perf_counter()
    report = {'torch': torch.__version__, 'cuda': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(0), 'architectures': torch.cuda.get_arch_list()}
    assert torch.__version__ == '1.8.1+cu111', report
    assert 'sm_86' in report['architectures'], report
    values = torch.ones((256, 256), device='cuda')
    product = values @ values
    assert torch.all(product == 256).item()
    torch.cuda.synchronize()
    report['gpu_initialization_and_matmul_seconds'] = time.perf_counter() - start

    from maskrcnn_benchmark import _C as mask_ops
    from models.ops import _C as model_ops
    from maskrcnn_benchmark.layers.roi_align import roi_align
    from models.ops import cython_bbox, cython_nms

    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9], [20, 20, 30, 30]],
                         dtype=torch.float32, device='cuda')
    scores = torch.tensor([0.9, 0.8, 0.7], device='cuda')
    for operators in (mask_ops, model_ops):
        assert operators.nms(boxes, scores, 0.5).tolist() == [0, 2]
    feature = torch.ones((1, 2, 8, 8), device='cuda', requires_grad=True)
    rois = torch.tensor([[0, 0, 0, 7, 7]], dtype=torch.float32, device='cuda')
    output = roi_align(feature, rois, (2, 2), 1.0, 2)
    assert torch.all(output == 1).item()
    output.sum().backward()
    assert torch.isfinite(feature.grad).all().item()
    assert feature.grad.abs().sum().item() > 0
    torch.cuda.synchronize()
    report['native_operator_checks'] = 'passed'
    report['maskrcnn_binary'] = mask_ops.__file__
    report['model_ops_binary'] = model_ops.__file__
    report['cython_modules'] = [cython_bbox.__file__, cython_nms.__file__]

    from maskrcnn_benchmark.config import cfg
    from maskrcnn_benchmark.modeling.detector import build_detection_model

    cfg.merge_from_file(args.config_file)
    model_start = time.perf_counter()
    model = build_detection_model(cfg).to('cuda')
    torch.cuda.synchronize()
    report['model_construction_seconds'] = time.perf_counter() - model_start
    report['parameter_count'] = sum(parameter.numel() for parameter in model.parameters())
    if args.with_data:
        from maskrcnn_benchmark.data import make_data_loader

        cfg.DATALOADER.NUM_WORKERS = 0
        cfg.TEST.IMS_PER_BATCH = 1
        loader = make_data_loader(cfg, is_train=False)[0]
        images, _, _ = next(iter(loader))
        model.eval()
        inference_start = time.perf_counter()
        with torch.no_grad():
            predictions = model(images.to('cuda'))
        torch.cuda.synchronize()
        report['real_image_inference_seconds'] = time.perf_counter() - inference_start
        report['real_image_tensor_shape'] = list(images.tensors.shape)
        report['detections'] = sum(len(prediction) for prediction in predictions)
        for prediction in predictions:
            assert torch.isfinite(prediction.bbox).all().item()
            assert torch.isfinite(prediction.get_field('scores')).all().item()
        report['real_data_check'] = 'passed'
    report['status'] = 'passed'
    report['total_seconds'] = time.perf_counter() - start
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
