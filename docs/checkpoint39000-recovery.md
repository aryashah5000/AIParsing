# Numerical checks and the 39,000-iteration checkpoint

`checkpoints/model_0039000.pth` was inspected without overwriting it. Its model
weights and optimizer tensors are finite. It strictly loads as standard
ResNet-50 (one group, width 64) with 62 parsing channels, rather than the local
ResNeXt-101 configuration. Its saved iteration and scheduler position are
39,000, with optimizer learning rates 0.001/0.002 and milestones
369,400/492,532. A matching configuration is available at
`configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_resume39000.yaml`.

The checkpoint does not store the class-name order. Confirm that the other
machine used the same IH-10K conversion and taxonomy before resuming training
or interpreting validation quality scores.

## Reproduced and corrected issues

- Fully ignored parsing crops had an undefined mean loss, and the empty-target
  branch returned an incompatible loss tuple. They now produce scalar zero
  losses connected to both heads, and skip quality supervision.
- The edge-target generator removed the batch dimension when there was only
  one region. It now removes only the channel dimension.
- A single valid pixel among ignored pixels lost its pixel dimension inside
  Lovasz loss. Indexing now preserves it.
- IoU-target generation swapped predictions and ground truth, preventing ignore
  labels from being filtered correctly. Arguments now follow the helper's
  contract, absent classes are omitted explicitly, and fully ignored regions
  receive no quality supervision.
- Edge supervision now excludes ignored pixels. If only one edge class is
  present, ordinary cross entropy replaces the degenerate balanced weights.
- Empty positive-proposal sets skip matching and produce empty parsing targets.
- Training checks each loss and the summed loss before backpropagation, and
  every available parameter gradient before an optimizer update. Non-finite
  values raise an error naming the iteration and affected tensors. Distributed
  ranks share the stop flag. Invalid updates cannot be checkpointed.
- The inference head returned four values while the detector expected three.
  Inference now has a consistent three-part return contract, including the
  legacy `parsing_net` caller.
- The IH-10K converter writes full-image semantic masks to `val_parsing`, while
  validation defaulted to `val_seg`. `GROUND_TRUTH_DIRECTORY` now selects the
  mask directory explicitly in both IH-10K early-stopping configurations.
- Validation projects only regions that meet the existing parsing-score
  threshold, retaining the original score ordering. On the same five real images,
  mIoU was identical before and after this optimization, while scoring time fell
  from 58.4 to 8.9 seconds. This is about a 6.6-fold improvement for this sample.

These are reproducible defects; they do not prove which defect caused the
historical run's NaNs. The supplied checkpoint was healthy before these changes.

## Windows DataLoader workers

A production run with four workers exposed a separate initialization defect:
`FLIP_MAP` was assigned only in the parent process's dataset constructor.
Windows spawn workers unpickle the dataset without rerunning that constructor,
so a horizontal flip raised `NameError`. The dataset now initializes the flip
map when reading a sample in each process. Its parsing class names are stored
on the dataset and carried into the workers. IH-10K left/right pairs, including
prosthesis and residual-limb labels, are derived from the annotation's parsing
taxonomy; the existing CIHP/MHP fallback maps remain available.

The spawned-worker regression tests force a horizontal flip and verify both
pixel movement and label swaps. All 20 tests passed, and a separate real-data
probe loaded eight samples through the production four-worker loader. Earlier
training probes had explicitly used zero workers and did not cover this path.

## Windows memory pressure at validation

The first full training run reached iteration 40,000, but starting validation
workers failed with `WinError 1455` while loading a PyTorch CUDA DLL. Four
training workers were still alive; validation attempted to create another four
processes. Windows reported insufficient paging-file-backed memory. The broken
pipe and worker-cleanup errors followed the worker startup failure. This
concerns system memory rather than the reported GPU memory allocation.

The laptop's IH-10K configurations now set `DATALOADER.NUM_WORKERS: 0`, and the
training entry point also forces validation loading into the main process on
Windows. This avoids extra spawned processes and their large DLL mappings.
No Windows paging-file settings were changed. Checkpoints are now saved before
validation begins, then updated with validation state after it succeeds. A
regression test verifies that a validation failure cannot discard the completed
optimizer update.

The failed production run had no saved checkpoint in its output folder, so
restarting restores the original iteration-39,000 checkpoint. After future
validation-boundary saves, `last_checkpoint` resumes the latest completed update.

## Verification

Use the isolated CUDA 11.1 environment:

```powershell
.\tools\sync_cuda111_source.ps1
.\tools\run_cuda111.ps1 -m unittest discover -s tests -p 'test_*.py'
```

The regression suite checks ignored/empty/single-region targets, one supervised
pixel, edge-loss gradients on CPU and CUDA, inference contracts, the configured
mask directory, and fail-fast behavior without poisoned weights/checkpoints.

Bounded probes restored the supplied model and optimizer and ran 30 real GPU
training updates with batch size one. Every checked loss and gradient was
finite. The 29 steps after initial warm-up averaged about 0.43 seconds per
iteration on this laptop. This is a short probe, not a long-run guarantee or a
measurement of the former three-image batch configuration. Probe updates were
discarded; the original checkpoint was not replaced.

The checkpoint also passed real-image inference with detections. Timing and
checkpoint inspection artifacts are under `.runtime/logs`, including
`training-probe-39000-fixed.json`, `checkpoint-39000.json`, and the original
checkpoint's SHA-256.

All 18 automated tests passed. A separate end-to-end smoke run also restored
the checkpoint through the real checkpointer, optimizer and scheduler, ran the
guarded trainer for exactly one update, and saved finite weights at iteration
39,001 under `.runtime/recovered-smoke-39001`. That smoke checkpoint is separate
from the original and is not automatically selected by the resume configuration.

The five-image validation sample extrapolates to roughly 31 minutes for all
1,055 validation images. Combined with the short batch-one training probe, the
prepared 60,000-iteration ceiling suggests roughly eight hours from iteration
39,000, including eleven full validations. A flat-score early stop around 50,000
would suggest roughly four to five hours. These are sample-based estimates,
not measured full-run durations; image shapes, detections, cooling, other system
load, and checkpoint saves can change them. The five-image mIoU is a diagnostic
sample and must not be reported as the full validation result.

## Resume configuration

No full training run was started. The prepared ResNet-50 configuration uses
batch size one, a fresh output folder `checkpoints/InclusiveHuman10k_R50_resume39000`,
and an absolute iteration ceiling of 60,000 (at most 21,000 updates beyond the
supplied checkpoint). Validation runs every 2,000 updates and early stopping
can finish sooner. The saved optimizer and learning-rate schedule are restored;
this does not silently replace the other machine's schedule with the R101
configuration's shorter milestones.

After confirming the class mapping, the corresponding command is:

```powershell
.\tools\run_cuda111.ps1 tools/train_net.py --config-file configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_resume39000.yaml
```

The isolated source directory's `checkpoints` junction points to the workspace
checkpoint directory, so relative checkpoint paths resolve consistently. The
source sync helper creates this junction if it is absent. The usual
`last_checkpoint` mechanism can override `MODEL.WEIGHT` inside a previously used
output folder; the prepared output folder is separate from older runs.
