"""Retain forward tensor references for inspection only after a numerical failure.

No per-layer GPU computation or synchronization is added. Retained storage can
still affect allocation lifetimes and can be changed by later in-place ops.
"""
import json
import torch
from .study_runtime import atomic_save


def write_json(value, path):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def tensors(value):
    if torch.is_tensor(value):
        yield value.detach()
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensors(item)


class PassiveTrace:
    def __init__(self, model):
        self.records = []
        self.handles = []
        self.modules = dict(model.named_modules())
        for name, module in self.modules.items():
            if not list(module.children()) or name in ('backbone', 'ParsingHead.Output'):
                def capture(layer, inputs, outputs, name=name):
                    if not model.training:
                        return
                    # Retain storage references only: no new GPU kernels, clones,
                    # reductions or per-layer host synchronization on the hot path.
                    self.records.append((name, list(tensors(inputs)), list(tensors(outputs))))
                self.handles.append(module.register_forward_hook(capture))

    def dump(self, destination):
        rows = []
        saved_first = False
        saved_large = False
        attention = {}
        for name, inputs, outputs in self.records:
            cpu_outputs = [value.cpu() for value in outputs]
            finite = all(bool(torch.isfinite(value).all()) for value in cpu_outputs)
            maxima = []
            for value in cpu_outputs:
                if value.is_floating_point() or value.is_complex():
                    valid = value[torch.isfinite(value)]
                    maxima.append(float(valid.abs().max()) if valid.numel() else None)
                else:
                    maxima.append(None)
            rows.append(dict(module=name, finite=finite, shapes=[list(v.shape) for v in cpu_outputs],
                             finite_absmax=maxima))
            record = None
            is_attention = name in tuple('ParsingHead.Head.feat.0.' + suffix
                                        for suffix in ('theta', 'phi', 'g', 'out'))
            is_large = not saved_large and any(v is not None and v > 1e4 for v in maxima)
            if (not finite and not saved_first) or is_large or is_attention:
                record = dict(name=name, inputs=[v.cpu() for v in inputs], outputs=cpu_outputs,
                              state={k: v.detach().cpu() for k, v in self.modules[name].state_dict().items()},
                              module_type=type(self.modules[name]).__name__)
            if is_attention:
                attention[name] = record
            # This is a diagnostic capture trigger, not a training/metric gate.
            # It runs only after an existing numerical guard has rejected a step.
            if is_large:
                atomic_save(record, destination / 'first_large_module.pth')
                saved_large = True
            if not finite and not saved_first:
                atomic_save(record, destination / 'first_nonfinite_module.pth')
                saved_first = True
        if attention:
            atomic_save(attention, destination / 'attention_intermediates.pth')
        write_json(rows, destination / 'layer_trace.json')


    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.records.clear()
