# Numerical failure diagnosis — November 20, 2026

Status: the captured corruption is confirmed; a fresh intermittent failure has
not yet been reproduced in the minimized live probes. No root-cause fix is
claimed. Production continuation was cleanly stopped at update 69100 and is
preserved. All new diagnostic weights remain under `.runtime/diagnosis-68517`.

## A deterministic failing trace check

Run from the repository root:

```bash
PYTHONPATH=. /home/arya/miniconda3/envs/aiparsing-rocm/bin/python tools/diagnose_captured_convolution.py \
  --capture checkpoints/fresh_study_seed103/combined_continuation/failures/iteration_0068517/first_large_module.pth \
  --mode recorded --report .runtime/diagnosis-68517/recorded.json
```

Actual result: exit 1, 846 mathematically impossible output values. The frozen
stem input maximum is 152.019897, weight maximum .704324, conservative absolute
output bound 2701.591342 (including tolerance), CPU output maximum 1283.257324,
and captured GPU output maximum 9.643523e28. Only the captured first 7x7
convolution is needed for this oracle. This demonstrates incorrect captured
activation data, not whether the error arose during computation, later memory
mutation, or GPU-to-CPU capture.

## Live reproduction boundary

The same harness in `--mode gpu --repeats 1000`, with both no-cache flags set,
completed 1000 passes. Maximum absolute GPU/CPU difference in the final pass
was .000732422. Runtime was 96.38 seconds. There is no reproducible isolated
convolution failure on which to base a convolution fix.

The prior 20-update full continuation replay also passed the original failed
update after a process restart. A long-run fault can remain intermittent even
when these checks pass.

`tools/diagnose_activation_lifetime.py` adds an immediate GPU clone of the
frozen stem output, then compares it with the retained tensor after each actual
training step. It also compares GPU-side and CPU-side mathematical-bound
checks. The first diagnostic segment completed 139 clean checks before a
clean stop to reduce CPU-only oracle overhead. NumPy subsequently replaces
redundant CPU tensor reductions without changing the GPU model operations.
Further results are recorded in per-segment `stem_checks.jsonl` and
`oracle_summary.json`. Added clones/checks alter timing and allocation
lifetimes, so clean instrumented runs do not establish production stability.

## Ranked, falsifiable hypotheses

1. Later overwrite/lifetime error: an immediate clone is correct but the
   retained output differs after downstream model execution.
2. Incorrect convolution execution dependent on context: immediate live
   outputs violate the bound, or isolated dynamic/context replays fail.
3. Capture/transfer error: GPU-side bounds pass but the CPU copy fails.

Allocation caching is a controlled execution factor for these hypotheses:
older experiments changed failure frequency when caching was bypassed. The
`--cache-mode enabled` diagnostic explicitly changes only those process-local
flags relative to the same checkpoint/instrumentation; its outputs are never
promoted. Metadata records the actual effective environment even though the
embedded parent checkpoint retains its original provenance.

A scoped kernel-log query found no matching GPU fault/reset. Lack of a log
message does not rule out a runtime or hardware problem. The readable sysfs
clock output did not identify the discrete GPU configuration, so no conclusion
about overclocking or undervolting is justified.

## Compatibility observation

Installed PyTorch is 2.13.0+rocm7.1, HIP 7.1.52802, on the documented Ubuntu
26.04/kernel 7.0 stack. AMD's versioned ROCm 7.1.1 Radeon matrix lists PyTorch
2.9.1 production support and Ubuntu 24.04.3/22.04.5 or RHEL 10.1. The installed
combination is outside that table; this motivates an isolated environment
comparison but does not establish causality. No packages, drivers, clocks,
production kernels, or study sources were changed.

Source: https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.1.1/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html

## What would prevent an unsupported conclusion

Do not call a restart, cache bypass, or a clean short replay a fix. A root-cause
claim requires a fresh failing execution, a minimized live trigger, and an A/B
change that removes that failure. The captured-data oracle is useful evidence,
but does not replace that live regression seam. Until then, keep the validated
66k checkpoint available and preserve all failure/recovery artifacts.

## Completed bounded results

- Recorded failure oracle: FAIL, 846 mathematically impossible values.
- Isolated live stem: 1000/1000 PASS.
- Instrumented no-cache training: 139 + 169 = 308 checked updates, all PASS.
- Matched cache-enabled segment: 200 checked updates, all PASS. It starts from
  the same saved diagnostic checkpoint as the 169-update no-cache segment.
  These segments do not show a caching-dependent failure at this budget.
- No first-convolution original/clone mismatch and no GPU/CPU bound-count
  disagreement were observed. Diagnostic sampling changes the workload and
  cannot rule out those mechanisms in the original uninstrumented failure.
- No production training or diagnostic process remains running. Production
  checkpoint remains 69100; diagnostic checkpoints were not promoted.

The skill's live-reproduction gate is not satisfied. The capture is a reliable
red artifact oracle, but fresh training replay is not yet reliably red. No
production patch or purported regression test for an unknown cause was added.
The next useful work requires a longer instrumented reproduction or a separate
runtime comparison, with enough failing executions to measure a difference.
Exact machine-readable results: `numerical-diagnosis-2026-11-20.json`.
