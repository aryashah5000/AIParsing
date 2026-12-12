# Latest failure: incorrect GPU activation data; diagnosis remains open

## Evidence superseding the earlier root-cause claim

`box_iou_stable_combined` failed at update 214 despite the attention arithmetic
fix and global gradient cap of 10. Update 213 is preserved. Its saved process
had seven parsing regions and enormous finite attention values; fresh replay
selected four regions and produced ordinary attention input magnitudes near 8.
The earlier attention overflow fix addresses a real numerical weakness, but
does not explain or resolve the upstream intermittent corruption.

The agent reproduced the failure with the actual CLI in an activated Conda
terminal at update **431**. This run used the approved stable plan and a
disposable directory, `.runtime/nonfinite-214/terminal-cli`. Richer failure-only
capture records finite magnitudes and the first large finite module output,
as well as theta/phi/g/out tensors for CPU replay.

The first recorded large output belongs to the frozen first convolution:

| Quantity | Captured value |
| --- | ---: |
| Input shape | 1 × 3 × 704 × 928 |
| Input maximum absolute value | 152.0199 |
| Weight maximum absolute value | 0.7043 |
| Strict convolution bound, max input × max per-filter absolute weight sum | 2701.321 |
| CPU convolution output maximum | 1573.946 |
| Captured GPU output maximum | 2.77897e29 |
| Output values exceeding the bound | 1860 |

Input and weights are finite. A correct application of this convolution cannot
produce the captured magnitude. Normal-input attention projections subsequently
reach approximately 1e25 and the attention gather contains NaNs. This proves
incorrect activation data in GPU execution, rather than merely an excessive
learning rate or an inherently nonfinite source image.

The trace retains storage references until failure, so the capture alone does
not distinguish an incorrect convolution result from a later overwrite of its
storage. The stem's FrozenBatchNorm implementation does not modify the conv
output in place. An additional bounded diagnostic snapshots the stem output
immediately to investigate the remaining timing ambiguity.

## Checks and limits

- CPU replay of the exact first-convolution inputs/weights stays within the
  bound. One hundred isolated GPU replays per backend also match CPU, with
  the normal MIOpen backend and native fallback, including find mode 2.
- Profiling confirms the normal backend calls `aten::miopen_convolution` and
  disabled-MIOpen fallback calls `aten::_slow_conv2d_forward`.
- Two hundred context-block forwards and 200 attention-block forwards across
  region counts 1, 4, 7, 8 and 16 match CPU under memory poisoning.
- One real-size native ROIAlign gradient comparison differed at seven entries
  after changing region counts. A subsequent 100 fixed-count and 500 dynamic-
  count replays passed. The one-off mismatch is not attributed as the NaN cause.
- GPU-specific kernel-log checks did not report a corresponding fault/reset.
- The allocator remains non-expandable. No global ROCm installation, driver,
  clock, cache or environment setting was modified.

An upstream [GemmFwdRest issue](https://github.com/ROCm/TheRock/issues/2458)
reports incorrect convolution outputs in a different Windows workload. It is
context, not proof that this run uses the same faulty solver or has the same
underlying cause. MIOpen's [documented find modes and algorithm controls](https://rocm.docs.amd.com/projects/MIOpen/en/docs-7.1.1/reference/env_variables.html)
were consulted; no unproven solver exclusion has been applied.

## Rejected workarounds and confirmed operator bug

The CPU frozen-stem workaround was retired: immediate snapshots established
that a later frozen layer can also acquire impossible values. Its prototype
and tests are archived under `.runtime/nonfinite-214/retired-cpu-stem`.
The CPU-stem plan is marked retired and rejected by the runner.

The following actual-CLI diagnostics still failed:

| Execution change | Failed update |
| --- | ---: |
| Native ATen convolution, MIOpen disabled | 224 |
| `HSA_ENABLE_SDMA=0` | 504 |
| `HIP_LAUNCH_BLOCKING=1` | 228 |
| Corrected NMS streams, dedicated training stream, fence after each update | 281 |

Thus MIOpen alone, asynchronous SDMA alone, or the NMS stream bug alone do
not explain or resolve this failure. None is a validated study workaround.

A separate, deterministic native-operator regression found a real bug in both
libraries' NMS and multiclass NMS: kernels launched on the default stream while
inputs were produced on PyTorch's current stream. All four regression cases
failed before the fix and passed after rebuilding. The kernels now use the
current stream and wait for their mask transfer before CPU consumption.
Binary publication during rebuild is atomic, preserving already running
processes' mapped libraries.

The runner can explicitly select a dedicated stream and fences GPU work after
each optimizer update. Provenance records stream mode, convolution backend,
operator binary hashes and native source hashes. These runtime correctness
changes preserve the study's losses and optimizer recipe. However, the actual
CLI with all of them still failed at update 281, again capturing an impossible
frozen first-convolution output. The stream fixes alone are not a validated workaround.

## Verification and allocator workaround

The GPU-enabled regression suite passes **54 tests and 62 subtests**. This
includes the formerly failing NMS cases and nondefault-stream ROIAlign/focal
forward/backward checks. Passing isolated operators is not proof that complete
training is healthy.

An actual-CLI diagnostic with process-local
`PYTORCH_NO_CUDA_MEMORY_CACHING=1` and
`PYTORCH_NO_HIP_MEMORY_CACHING=1` completed **880 finite updates** before the
process was terminated. It had saved update 500; no clean-stop claim is made
for that first process. No corresponding kernel fault/OOM message was found
in the scoped kernel-log query.

An isolated copy of the saved update-500 checkpoint then resumed through
**update 1051**, all finite, and completed a supervisor-requested clean stop
with matching checkpoint/history/log update counts. Mean measured step time
for updates 501–1051 was **0.8285 seconds**. Artifacts:
`.runtime/nonfinite-214/no-cache-cli` and
`.runtime/nonfinite-214/no-cache-resume-cli`. A separate 4 MiB allocation probe
confirmed zero bytes allocated/reserved in the caching allocator, verifying
that these flags actually bypass it on this installation.

This supports bypassing GPU allocation caching as a provisional workaround;
it does **not** identify the underlying corrupting kernel or establish that
60k updates are safe. Cache bypass also changes allocation/synchronization
behavior, so success cannot by itself prove a defect in the allocator.

`configs/studies/ih10k_fresh_seed103.no_cache.json` retains the existing
60k budget, schedule, paired initialization, log-IoU box objective and cap 10,
with the tested dedicated GPU stream. Launch **both** arms with both no-cache
environment flags set to `1`. The flags are now recorded in comparison/resume
provenance. Standalone validation and diagnostics restore them before GPU
initialization and reject incompatible changes after initialization.
All failed checkpoints remain intact. Disposable diagnostic checkpoints are
not promoted to study results.

Final audited fresh-launch, resume and regression results are recorded in
`fresh-study-no-cache-verification-2026-11-18.json` after completion.
