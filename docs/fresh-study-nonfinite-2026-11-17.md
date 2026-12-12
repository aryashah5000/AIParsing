# Nonfinite loss at fresh-study update 268

The first user-launched combined run stopped before optimizer update 268.
CE, Lovasz, boundary, quality, and total losses were nonfinite; the reported
detection losses remained finite. The existing guard correctly rejected the
update. `updates.jsonl` contains 267 completed updates. No model checkpoint
was saved because the run had not reached its first 500-update checkpoint.
The failed directory `checkpoints/fresh_study_seed103/combined` is preserved.

**Root cause remains unestablished.** A fresh diagnostic replay with forward
finiteness checks completed 320 updates, and a separate replay without those
synchronization-heavy hooks completed 600 updates. Neither reproduced the
reported failure. GPU training was already observed not to be bitwise
deterministic; these successful replays neither invalidate the reported error
nor prove the underlying issue is fixed. No clipping, LR reduction, altered
loss balance, skipped batch, or automatic retry was introduced.

## Recovery defect corrected

The study runner now saves after the first completed update as well as at its
planned periodic checkpoints. It catches the typed pre-optimizer numerical
guard failure and restores pre-step RNG and forward-mutated model buffers.
If model and optimizer state are finite, it checkpoints the last completed
update. Invalid model state is retained separately for diagnosis, never
written over `latest.pth`.

On failure the runner records:

- `failure.json`: failed/completed iteration, dataset indices, image filenames,
  and whether a recovery checkpoint was saved.
- `failure_batch.pth`: exact transformed inputs/targets and pre-forward RNG.
- `latest.pth`: last completed finite model/optimizer/scheduler/RNG state, when
  recoverable. `nonfinite_model.pth` is diagnostic-only if state is invalid.

The guard still raises and stops; it does not silently skip the failing update.
The recovery context is shared by control and candidate and does not change
their losses or optimizer settings. Source provenance therefore requires a
new run directory for the original attempt, which has no resumable checkpoint.
Use the same current code for both variants and keep it fixed once started.

## Verification and next attempt

A regression exercises actual guard rejection after random draws and a
BatchNorm forward, checking buffer and RNG rollback. An end-to-end disposable
GPU run injected failure at update 2, saved update 1, then resumed the same
dataset index and completed update 4 after removing the injected fault.
Full GPU-enabled suite: **35 passed, 58 subtests passed**.
The initial CPU-only full-suite attempt stalled and was terminated; the final
GPU suite used bounded CPU threading. Local logs and snapshots are under
`.runtime/nonfinite-268/`, a deliberately retained diagnostic directory.
See [machine-readable results](fresh-study-nonfinite-2026-11-17.json).

The next real attempt must start again from the unchanged shared initialization,
not one of these diagnostic snapshots. Suggested fresh output directory:
`checkpoints/fresh_study_seed103/combined_retry1`. The original control command
can still use `checkpoints/fresh_study_seed103/baseline` if it is unused.
Use the retry directory's history when selecting the completed pair. No long
replacement run was launched by the agent.
