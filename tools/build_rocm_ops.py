"""Build native operators in isolation using the active ROCm PyTorch environment.

Run from the repository root: python tools/build_rocm_ops.py
Generated HIP sources and compiler outputs stay under .runtime.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    import torch

    if torch.version.hip is None:
        raise RuntimeError('Activate a ROCm PyTorch environment first')
    root = Path(__file__).resolve().parents[1]
    stage = root / '.runtime/rocm-build-source'
    stage.mkdir(parents=True, exist_ok=True)
    for directory in ('models/ops', 'maskrcnn_benchmark'):
        target = stage / directory
        target.mkdir(parents=True, exist_ok=True)
        # HIP conversion emits extra *_hip.cpp files. Never feed generated
        # translation units back into the next build alongside CUDA originals.
        if (target / 'csrc').exists():
            shutil.rmtree(target / 'csrc')
        shutil.copytree(root / directory / 'csrc', target / 'csrc')
    for name in ('setup_rcnn.py', 'setup_ssd.py', 'cython_bbox.pyx', 'cython_nms.pyx'):
        shutil.copy2(root / 'models/ops' / name, stage / 'models/ops' / name)
    shutil.copy2(root / 'setup.py', stage / 'setup.py')
    env = os.environ.copy()
    env.setdefault('ROCM_HOME', '/usr')
    env.setdefault('PYTORCH_ROCM_ARCH', 'gfx1201')
    env.setdefault('MAX_JOBS', '2')
    env['FORCE_CUDA'] = '1'
    for name, cwd, setup in (
        ('models', root, stage / 'models/ops/setup_rcnn.py'),
        ('benchmark', stage, stage / 'setup.py'),
    ):
        subprocess.run([
            sys.executable, str(setup), 'build_ext',
            '--build-temp', str(root / '.runtime/rocm-build-temp' / name),
            '--build-lib', str(root / '.runtime/rocm-build-lib' / name),
        ], cwd=cwd, env=env, check=True)
    subprocess.run([sys.executable, 'setup_ssd.py', 'build_ext', '--inplace'],
                   cwd=stage / 'models/ops', env=env, check=True)
    # Publish only after all builds succeed. Keep Windows binaries untouched.
    for source, destination in (
        (root / '.runtime/rocm-build-lib/models', root / 'models/ops'),
        (root / '.runtime/rocm-build-lib/benchmark/maskrcnn_benchmark', root / 'maskrcnn_benchmark'),
        (stage / 'models/ops', root / 'models/ops'),
    ):
        for binary in source.glob('*.so'):
            # Replacing an inode keeps already-running diagnostic processes on
            # their old binary. Overwriting a mapped .so can crash those users.
            temporary = destination / ('.%s.%d.tmp' % (binary.name, os.getpid()))
            try:
                shutil.copy2(binary, temporary)
                os.replace(temporary, destination / binary.name)
            finally:
                if temporary.exists():
                    temporary.unlink()


if __name__ == '__main__':
    main()
