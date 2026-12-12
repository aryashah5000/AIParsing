"""Private single-GPU browser demo and portable, explicitly precomputed fallback.

Uses the checkpoint's exact inference config and ROCm execution settings.
Run from the repo root; no changes to training sources or saved checkpoints.
"""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 20 * 1024 * 1024


def data_url(image, format='PNG'):
    stream = io.BytesIO()
    image.save(stream, format=format)
    return 'data:image/{};base64,'.format(format.lower()) + base64.b64encode(stream.getvalue()).decode()


class Predictor:
    def __init__(self, checkpoint, data_root, manifest, legacy_config=None, execution_stream=None):
        # Must precede torch initialization.
        from utils.study_allocator import configure_allocator, restore_memory_caching_environment
        configure_allocator(os.environ)
        import torch
        import numpy as np
        from PIL import Image
        from maskrcnn_benchmark.config import cfg
        from maskrcnn_benchmark.engine.study_runtime import configure_convolution_backend, configure_gpu_stream
        from maskrcnn_benchmark.modeling.detector import build_detection_model
        self.torch, self.np, self.Image = torch, np, Image
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        provenance = saved.get('provenance', {})
        restore_memory_caching_environment(os.environ, provenance.get('memory_caching_environment', {
            'PYTORCH_NO_CUDA_MEMORY_CACHING': '1', 'PYTORCH_NO_HIP_MEMORY_CACHING': '1'}),
                                           gpu_initialized=torch.cuda.is_initialized())
        os.environ['MIOPEN_FIND_MODE'] = provenance.get('miopen_find_mode', '2')
        if provenance.get('config'):
            cfg.merge_from_other_cfg(type(cfg).load_cfg(provenance['config']))
        elif legacy_config:
            cfg.merge_from_file(str(legacy_config))
            cfg.AIParsing.CE_WEIGHTS_FILE = ''
            cfg.AIParsing.CE_MULTIPLIER = 1.
            cfg.AIParsing.LOVASZ_MULTIPLIER = 1.
        else:
            raise ValueError('A legacy checkpoint requires its explicit config')
        configure_convolution_backend(provenance.get('convolution_backend', 'miopen'))
        self.stream = execution_stream if execution_stream is not None else configure_gpu_stream(provenance.get('gpu_stream', 'dedicated'))
        self.model = build_detection_model(cfg)
        self.model.load_state_dict(saved['model'], strict=True)
        self.model.to(cfg.MODEL.DEVICE).eval()
        self.cfg = cfg.clone()
        self.checkpoint = str(checkpoint)
        self.iteration = saved['iteration']
        del saved
        self.root = data_root
        self.manifest = json.loads(manifest.read_text())
        metadata = json.loads((data_root / 'annotations/val.json').read_text())
        self.names = metadata['categories'][0]['parsing']
        # Stable Pascal-style bit palette; common to GT and predictions.
        colors = []
        for label in range(len(self.names)):
            value, rgb = label, [0, 0, 0]
            for shift in range(8):
                for channel in range(3):
                    rgb[channel] |= ((value >> channel) & 1) << (7 - shift)
                value >>= 3
            colors.append(rgb)
        self.palette = np.asarray(colors, dtype=np.uint8)

    def info(self):
        return dict(examples=self.manifest['examples'], iteration=self.iteration,
                    model='Combined candidate', comparison='Matched control comparison pending',
                    classes=[dict(id=i, name=n, color=self.palette[i].tolist())
                             for i, n in enumerate(self.names)])

    def read_image(self, payload):
        from PIL import ImageOps
        image = self.Image.open(io.BytesIO(payload))
        if image.width * image.height > 40_000_000:
            raise ValueError('Please choose a photo below 40 megapixels.')
        return ImageOps.exif_transpose(image).convert('RGB')

    def predict(self, image, example=None):
        from maskrcnn_benchmark.data.transforms import build_transforms
        from maskrcnn_benchmark.structures.bounding_box import BoxList
        from maskrcnn_benchmark.structures.image_list import to_image_list
        from maskrcnn_benchmark.modeling.roi_heads.parsing_head.inference import iter_parsing_results
        torch, np = self.torch, self.np
        start = time.perf_counter()
        # Empty target supports the same resize transform used for validation.
        target = BoxList(torch.empty((0, 4)), image.size, mode='xyxy')
        tensor, _ = build_transforms(self.cfg, is_train=False)(image, target)
        images = to_image_list([tensor], self.cfg.DATALOADER.SIZE_DIVISIBILITY)
        prediction = np.zeros((image.height, image.width), dtype=np.uint8)
        with torch.no_grad():
            outputs = self.model(images.to(self.cfg.MODEL.DEVICE))
            if outputs and len(outputs[0]):
                boxes = outputs[0].to('cpu').resize(image.size)
                scores = np.asarray(boxes.get_field('parsing_scores'))
                if not np.isfinite(scores).all():
                    raise RuntimeError('Nonfinite model scores; restart the demo server.')
                order = scores.argsort()
                boxes = boxes[order[scores[order] >= self.cfg.AIParsing.SEMSEG_SCORE_THRESH]]
                if len(boxes):
                    probabilities = boxes.get_field('parsing')
                    if torch.is_tensor(probabilities):
                        probabilities = probabilities.numpy()
                    if not np.isfinite(probabilities).all():
                        raise RuntimeError('Nonfinite parsing output; restart the demo server.')
                    for part in iter_parsing_results(probabilities, boxes):
                        np.copyto(prediction, part, where=part > 0)
        result = self.render(image, prediction)
        result.update(seconds=round(time.perf_counter() - start, 2), source='live',
                      iteration=self.iteration)
        if example:
            path = self.root / 'val_parsing' / (Path(example['file_name']).stem + '.png')
            with self.Image.open(path) as mask:
                gt = np.array(mask)
            result['ground_truth'] = self.render(image, gt)['overlay']
        return result

    def render(self, image, mask):
        np = self.np
        display = image.copy()
        display.thumbnail((1400, 1400))
        resized = np.array(self.Image.fromarray(mask).resize(display.size, self.Image.Resampling.NEAREST))
        pixels = np.array(display)
        valid = (resized > 0) & (resized < len(self.names))
        colors = self.palette[np.minimum(resized, len(self.names) - 1)]
        pixels[valid] = (0.48 * pixels[valid] + 0.52 * colors[valid]).astype(np.uint8)
        return dict(original=data_url(display, 'JPEG'), overlay=data_url(self.Image.fromarray(pixels)),
                    labels=[int(i) for i in np.unique(mask) if 0 < i < len(self.names)])


class ComparisonPredictor:
    def __init__(self, changed_checkpoint, control_checkpoint, control_config, data_root, manifest):
        self.changed = Predictor(changed_checkpoint, data_root, manifest)
        self.control = Predictor(control_checkpoint, data_root, manifest,
                                 legacy_config=control_config, execution_stream=self.changed.stream)
        for key in ('INPUT', 'TEST'):
            if getattr(self.control.cfg, key).dump() != getattr(self.changed.cfg, key).dump():
                raise ValueError('Inference settings differ between models: ' + key)
        for key in ('SEMSEG_SCORE_THRESH', 'NUM_PARSING', 'RESOLUTION'):
            if getattr(self.control.cfg.AIParsing, key) != getattr(self.changed.cfg.AIParsing, key):
                raise ValueError('Parsing inference settings differ: ' + key)
        self.root, self.manifest = data_root, self.changed.manifest
        self.iteration = self.changed.iteration

    def info(self):
        result = self.changed.info()
        result.update(model='Historical control versus changed model',
                      comparison='Historical comparison; training initialization, schedule and runtime differed.',
                      models={role: dict(iteration=model.iteration, checkpoint=model.checkpoint,
                                         label='Control · original Windows model' if role == 'control' else 'Changed · weighted CE + loss balance')
                              for role, model in [('control', self.control), ('changed', self.changed)]})
        return result

    def read_image(self, payload):
        return self.changed.read_image(payload)

    def predict(self, image, example=None):
        started = time.perf_counter()
        control = self.control.predict(image)
        changed = self.changed.predict(image, example)
        return dict(original=changed['original'], control=control['overlay'], changed=changed['overlay'],
                    ground_truth=changed.get('ground_truth'), source='live',
                    seconds=round(time.perf_counter() - started, 2),
                    labels=sorted(set(control['labels']) | set(changed['labels'])),
                    models={role: dict(iteration=result['iteration'], seconds=result['seconds'], labels=result['labels'])
                            for role, result in [('control', control), ('changed', changed)]})


def handler_for(predictor):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, content, mime='application/json'):
            if not isinstance(content, bytes):
                content = json.dumps(content).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/':
                return self.send(200, (ROOT / 'demo/index.html').read_bytes(), 'text/html; charset=utf-8')
            if path == '/api/info':
                return self.send(200, predictor.info())
            if path == '/health':
                return self.send(200, dict(ready=True, iteration=predictor.iteration))
            self.send(404, dict(error='Not found'))

        def do_POST(self):
            # Same-origin browser requests only; no public CORS or file paths.
            origin = self.headers.get('Origin')
            if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                return self.send(403, dict(error='Cross-origin request rejected'))
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= LIMIT:
                    return self.send(413, dict(error='Upload limit: 20 MB'))
                payload = self.rfile.read(length)
                path = urlsplit(self.path).path
                if path == '/api/example':
                    image_id = json.loads(payload)['id']
                    example = next((e for e in predictor.manifest['examples'] if e['id'] == image_id), None)
                    if example is None:
                        return self.send(404, dict(error='Unknown prepared example'))
                    image = predictor.read_image((predictor.root / 'val_img' / example['file_name']).read_bytes())
                elif path == '/api/predict':
                    image, example = predictor.read_image(payload), None
                else:
                    return self.send(404, dict(error='Not found'))
                self.send(200, predictor.predict(image, example))
            except (ValueError, KeyError, OSError) as error:
                self.send(400, dict(error=str(error)))
            except Exception:
                traceback.print_exc()
                self.send(500, dict(error='Inference failed. Check the Linux server log.'))
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/fresh_study_seed103/combined_continuation/model_0066000.pth', help='Changed model')
    parser.add_argument('--control-checkpoint', type=Path, default=ROOT / 'checkpoints/InclusiveHuman10k_R50_continue60000/model_resume_0060000.pth')
    parser.add_argument('--control-config', type=Path, default=ROOT / 'configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_continue60000.yaml')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'InclusiveHuman-10K-aiparsing')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'demo/examples.json')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--export', type=Path, help='Generate a standalone offline fallback and exit')
    args = parser.parse_args()
    predictor = ComparisonPredictor(args.checkpoint, args.control_checkpoint, args.control_config,
                                    args.data_root, args.manifest)
    if args.export:
        results = {}
        for example in predictor.manifest['examples']:
            print('Exporting', example, flush=True)
            image = predictor.read_image((predictor.root / 'val_img' / example['file_name']).read_bytes())
            result = predictor.predict(image, example)
            result['source'] = 'precomputed'
            results[str(example['id'])] = result
        data = dict(info=predictor.info(), results=results)
        html = (ROOT / 'demo/index.html').read_text()
        embedded = json.dumps(data).replace('<', '\\u003c')
        html = html.replace('/*OFFLINE_DATA*/null', embedded)
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text(html)
        print('Saved offline fallback:', args.export, flush=True)
        return
    # A single request thread keeps the model and dedicated GPU stream together.
    server = HTTPServer(('127.0.0.1', args.port), handler_for(predictor))
    server.timeout = 120
    print('Demo ready at http://127.0.0.1:{}'.format(args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
