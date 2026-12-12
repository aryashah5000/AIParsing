# Original NaN failure remains unresolved: collect live evidence

The user's selected runtime environment values rule out inherited
`expandable_segments=True` as the explanation of their crashes. The separate
allocator-on reproductions are not evidence that it was active originally.
No change to LR, class weights, loss coefficients, or numerical guard policy
has been justified by the original failure so far.

Additional disposable checks with the original update-900 checkpoint:

- Passive layer-reference capture continued finitely through update 1625,
  without per-layer GPU reduction kernels or synchronization; it was stopped
  to switch to a closer CLI reproduction.
- Fifty fixed-update trials with small-pool NaN poisoning also stayed finite.
- A diagnostic-only clone using the full CLI loop, activated Conda and the
  user's empty `LD_LIBRARY_PATH` completed through update **2000** without
  failure. It retained the full runner's recovery context and logging; CPU
  numerical inspection was enabled only if a GPU guard failed.
- The actual source run's checkpoint remains at update **900**, untouched.

These observations do not invalidate the user's failure or identify its
cause. The transient process-local evidence was not included in the first
checkpoint/batch capture.

The user subsequently ran the prepared diagnostic in their own terminal.
It completed **900 → 1900** without a numerical failure, recorded in
`.runtime/study-numerics-user-901/status.json`. The recorded environment,
allocator, precision, GPU architecture and thread settings match the
agent's diagnostic runtime. The layer-reference collector can affect memory
lifetime, so this success does not establish that the original failure is
fixed. A separate bounded fresh-start CLI run without layer hooks completed
**0 → 2000** with finite losses and gradients and stopped safely at its
diagnostic limit (exit code 0). Its log is
`.runtime/nonfinite-901/fresh-cli.log`. It used the actual runner, approved
plan, shared initialization, full recovery context and per-update logging;
the wrapper only requested a clean stop at update 2000. It did not run
validation or retain layer outputs. This also failed to reproduce the
original crash; it does not identify a root cause. Its weights are diagnostic
artifacts, not a replacement study candidate.

## Prepared diagnostic

```bash
PYTHONPATH=. python -u tools/diagnose_study_numerics.py \
  --run checkpoints/fresh_study_seed103/combined_retry1 \
  --output .runtime/study-numerics-user-901 \
  --updates 1000
```

This uses a separate diagnostic directory and does not overwrite the source
checkpoint, logs, history, or proposed experiment plan. It loads model,
optimizer, scheduler and RNG at update 900, replays the same sampler position,
then stops at update 1900 or a numerical failure. It does not run validation,
use test data, or produce research results. It records relevant environment,
actual allocator, architecture, precision and thread settings in `runtime.json`.

The passive hooks retain storage references only: they do not add per-layer
GPU computations or CPU synchronization during successful steps. Retention
can still affect memory layout/lifetime, and later in-place operations can
modify aliased values. A successful diagnostic is not proof of a fix.

On failure, `layer_trace.json` and `first_nonfinite_module.pth` identify the
first retained nonfinite output and its inputs/weights when present. The
guard now captures CPU-side values immediately on rejection, before rollback
and teardown, in `guard_values.json`; it never suppresses a GPU guard error
if CPU values happen to disagree. `failure.pth` retains the current diagnostic
model, optimizer, scheduler, transformed batch, and pre-forward RNG.

The ordinary runner also retains CPU guard diagnostics in `failure.json` and
`failure_values.pth`. No bad sample is skipped or automatically retried.

Verification: full suite **39 tests and 58 subtests passed**. Regression tests
cover retaining CPU failure values and the first bad module's inputs/output.
A real-GPU three-update diagnostic smoke run completed from 900 to 903 in
`.runtime/nonfinite-901/tool-smoke`. This verifies the collector, not the
root cause. Source/provenance checks still intentionally prevent silently
resuming the real study under changed code; the command above is an explicit,
bounded diagnostic continuation only.

## Continuing the study with the unresolved failure recorded

The bounded checks do not prove a fix. The current runner still rejects
nonfinite losses and gradients before an optimizer update; it now also saves
CPU copies of rejected values to distinguish actual NaNs from a backend guard
disagreement if a failure recurs. There is no evidence-based reason yet to
lower the LR, change the approved objective, skip an image, or suppress a guard.

The old run's source signature differs from the instrumented runner. An
explicit new run from the same shared iteration-zero initialization preserves
that distinction and leaves both failed attempts intact:

```bash
PYTHONPATH=. python -u tools/run_fresh_study.py \
  --mode train --variant combined \
  --plan configs/studies/ih10k_fresh_seed103.proposed.json \
  --output checkpoints/fresh_study_seed103/combined_retry2
```

This is the ordinary study command, not another bounded diagnostic. The user
runs long training. Both candidate and control must use the same runner
sources and pinned runtime for their histories to compare successfully.
