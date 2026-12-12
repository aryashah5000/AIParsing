import json
from pathlib import Path
import tempfile
import unittest

import torch


class BadLayer(torch.nn.Module):
    def forward(self, value):
        return value * float('nan')


class PassiveTraceTests(unittest.TestCase):
    def test_failure_dump_retains_first_large_finite_output(self):
        from maskrcnn_benchmark.engine.numerics_trace import PassiveTrace
        layer = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(1e10)
        model = torch.nn.Sequential(layer, BadLayer())
        trace = PassiveTrace(model)
        try:
            model(torch.ones(1, 1))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                trace.dump(path)
                record = torch.load(path / 'first_large_module.pth', weights_only=False)
                self.assertEqual(record['name'], '0')
                torch.testing.assert_close(record['inputs'][0], torch.ones(1, 1))
                torch.testing.assert_close(record['outputs'][0], torch.full((1, 1), 1e10))
                rows = json.loads((path / 'layer_trace.json').read_text())
                self.assertEqual(rows[0]['finite_absmax'], [1e10])
        finally:
            trace.close()

    def test_failure_dump_retains_attention_projections_for_cpu_replay(self):
        from maskrcnn_benchmark.engine.numerics_trace import PassiveTrace
        from models.ops.nonlocal2d import NonLocal2d
        model = torch.nn.Module()
        model.ParsingHead = torch.nn.Module()
        model.ParsingHead.Head = torch.nn.Module()
        model.ParsingHead.Head.feat = torch.nn.Sequential(NonLocal2d(32, 32, 32))
        trace = PassiveTrace(model)
        try:
            value = torch.randn(1, 32, 4, 4)
            model.ParsingHead.Head.feat(value)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                trace.dump(path)
                records = torch.load(path / 'attention_intermediates.pth', weights_only=False)
                prefix = 'ParsingHead.Head.feat.0.'
                self.assertEqual(set(records), {prefix + s for s in ('theta', 'phi', 'g', 'out')})
                torch.testing.assert_close(records[prefix + 'theta']['inputs'][0], value)
        finally:
            trace.close()

    def test_captures_first_bad_output_and_inputs_without_replacing_forward(self):
        from maskrcnn_benchmark.engine.numerics_trace import PassiveTrace
        model = torch.nn.Sequential(torch.nn.ReLU(), BadLayer())
        trace = PassiveTrace(model)
        try:
            output = model(torch.tensor([1., -1.]))
            self.assertTrue(torch.isnan(output).all())
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                trace.dump(path)
                rows = json.loads((path / 'layer_trace.json').read_text())
                self.assertTrue(rows[0]['finite'])
                self.assertFalse(rows[1]['finite'])
                record = torch.load(path / 'first_nonfinite_module.pth', weights_only=False)
                self.assertEqual(record['name'], '1')
                self.assertTrue(torch.equal(record['inputs'][0], torch.tensor([1., 0.])))
                self.assertTrue(torch.isnan(record['outputs'][0]).all())
        finally:
            for handle in trace.handles:
                handle.remove()
