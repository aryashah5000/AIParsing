"""Pin the study's ROCm allocator before importing/initializing PyTorch."""
import re


KEYS = ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_HIP_ALLOC_CONF')


def configure_allocator(environment):
    inherited = {key: environment.get(key) for key in KEYS}
    effective = next((environment[key] for key in KEYS if key in environment), '')
    effective, changed = re.subn(r'(\bexpandable_segments\s*:\s*)(True|False)',
                                 r'\g<1>False', effective)
    if not changed:
        effective = effective.rstrip(', ') + (',' if effective.strip(', ') else '') + 'expandable_segments:False'
    # Keep aliases consistent: otherwise different PyTorch/HIP releases may
    # select a different inherited value. Changes affect this process only.
    for key in KEYS:
        environment[key] = effective
    return dict(inherited=inherited, effective=effective)


def restore_memory_caching_environment(environment, record, gpu_initialized=False):
    """Restore checkpoint allocator flags before any GPU allocations are made."""
    if not record:  # Legacy checkpoints did not record these flags.
        return
    allowed = {'PYTORCH_NO_CUDA_MEMORY_CACHING', 'PYTORCH_NO_HIP_MEMORY_CACHING'}
    if set(record) != allowed or any(
            value is not None and not isinstance(value, str) for value in record.values()):
        raise ValueError('Invalid checkpoint memory-caching environment')
    if gpu_initialized and any(environment.get(key) != value for key, value in record.items()):
        raise RuntimeError('Memory-caching settings must be restored before GPU initialization')
    for key, value in record.items():
        if value is None:
            environment.pop(key, None)
        else:
            environment[key] = value
