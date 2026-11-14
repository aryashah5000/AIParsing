#!/usr/bin/env python
"""Validate the runtime for the CUDA or ROCm AIParsing environment."""

import sys


def main():
    if sys.version_info < (3, 7):
        raise SystemExit(
            "AIParsing requires Python 3.7 or newer; found {}.".format(
                ".".join(str(part) for part in sys.version_info[:3])
            )
        )
    try:
        import torch
    except ImportError:
        raise SystemExit(
            "PyTorch is not installed in this environment. Activate the "
            "environment created from an AIParsing environment file."
        )
    if not torch.cuda.is_available():
        raise SystemExit(
            "PyTorch cannot access an accelerator. Install the ROCm build for "
            "AMD GPUs or the CUDA build for NVIDIA GPUs, and verify the host "
            "driver/runtime."
        )
    backend = "ROCm {}".format(torch.version.hip) if torch.version.hip else "CUDA {}".format(torch.version.cuda)
    print("Using Python {} with PyTorch {} ({})".format(
        sys.version.split()[0], torch.__version__, backend
    ))


if __name__ == "__main__":
    main()
