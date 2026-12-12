# Linux ROCm migration verification — November 16, 2026

The `windows` branch's current custom operators compile for the RX 9070 XT.
No torchvision replacement or model/loss intervention was introduced.

## Environment

- Ubuntu 26.04, kernel `7.0.0-43-generic`.
- Existing Conda environment: `/home/arya/miniconda3/envs/aiparsing-rocm`.
- Python 3.11.18, PyTorch `2.13.0+rocm7.1` (HIP `7.1.52802`).
- Ubuntu ROCm 7.1 packages; `/usr/bin/hipcc`.
- GPU 0: AMD Radeon RX 9070 XT, `gfx1201`, 16 GB. GPU 1 is the CPU's
  integrated graphics. Builds here target `gfx1201` only.
- Added `ninja`, `pytest`, and `scikit-image` with their dependencies.
- `python -m pip check` passed. Local package snapshot:
  `.runtime/aiparsing-rocm-packages.txt`.

GPU commands need execution outside the agent's filesystem sandbox because
its `/dev` does not expose `/dev/kfd` or `/dev/dri`. Host `rocminfo` sees the
9070 XT successfully; no device permission changes were necessary.

## Rebuild and check

From the repository root:

```bash
conda activate aiparsing-rocm
python tools/build_rocm_ops.py
python -m pytest -q tests
```

The helper stages sources under `.runtime/rocm-build-source`, lets PyTorch
HIP-convert the current CUDA sources, builds both `models.ops._C` and
`maskrcnn_benchmark._C`, and compiles the two Cython extensions. It copies
Linux `.so` files into the matching source packages after successful builds.
Windows `.pyd` files and canonical kernel sources remain untouched. Generated
HIP code, compiler objects, and logs remain under `.runtime`.

Default build settings are `ROCM_HOME=/usr`, `PYTORCH_ROCM_ARCH=gfx1201`,
`MAX_JOBS=2`, and `FORCE_CUDA=1`; the first three can be overridden. These are
machine-local binaries, not portable tracked artifacts.

`main` had previous Linux HIP builds. Its two small Python compatibility
fixes were reapplied here:

- Use the public PyTorch download helper if the old private import is absent.
- Move tensor indices to the parsing mask's device before indexing. Parsing
  masks deliberately stay on CPU when target boxes move to GPU.

## Measurements

- Full regression suite: **28 passed, 10 subtests passed** on the GPU-enabled
  host. Deprecation warnings remain.
- Custom active ROIAlign matches torchvision forward values and input
  gradients for both alignment settings, adaptive/fixed sampling, fractional,
  out-of-bounds, and small ROIs. Explicit float32 tolerances:
  forward `rtol=1e-5, atol=1e-5`; backward `rtol=1e-4, atol=1e-5`.
- Both custom NMS libraries match their CPU implementations on fixed,
  distinct-score boxes with known expected suppression (legacy inclusive
  box coordinates). This does not exhaustively establish tie-order parity.
- Frozen checkpoint loads with `strict=True`: all 398 state entries match.
- Validation image `LDBodyParsing_000008.jpg` completed full inference with
  five detections and parsing outputs. First forward took about 1.85 seconds;
  this single cold measurement is **not a throughput estimate**.
- Full model with synthetic foreground targets completed all seven losses
  and backward with finite gradients. No optimizer step or checkpoint write.
  Synthetic targets test mechanics, not accuracy or real-data training cost.

Local detailed logs: `.runtime/rocm-tests.log`,
`.runtime/rocm-model-smoke.log`, `.runtime/rocm-build-models.log`,
`.runtime/rocm-build-benchmark.log`, `.runtime/rocm-build-cython.log`.

Frozen checkpoint: 405,865,111 bytes; archive CRC check passed; SHA-256:
`e64c6409c4d3050c07b06fc5334fea845754f3fe388dd9f2d095048db0a3ceea`.
No source-side checksum was available to establish transfer equality.

## Remaining study gates

**Update:** Full Linux validation is now complete. See
[the baseline comparison](linux-baseline-validation-2026-11-16.md). Reconstructed
validation GT class totals match Windows, but common mIoU differs beyond the
predeclared diagnostic tolerance. The paragraphs below describe the initial
operator-verification boundary, before that full validation.

These checks establish executable operators, not Windows/Linux prediction
parity or unchanged validation mIoU. No per-image Windows reference was found
among the transferred baseline reports. A saved aggregate confusion matrix
cannot prove per-image parity. Establish an appropriate fixed validation
reference before attributing gains to weighting.

The available `InclusiveHuman-10K/annotations/val.json` is polygon metadata,
not the handoff's converted one-person parsing dataset. Check converted-data
availability and paths before launching any study run; do not substitute a
different conversion silently. No experiment training was launched.
