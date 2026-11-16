# Validation-based training for InclusiveHuman-10K

From the activated `segformerhuman` environment, run:

```powershell
$env:AIPARSING_INCLUSIVE_ROOT = 'C:\Projects\AIParsing\InclusiveHuman-10K-aiparsing'
python tools/train_net.py --config-file configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R101_early_stopping.yaml
```

This is a tunable local training policy, not a verified IH-10K paper schedule.
The existing `75epoch` configuration remains available. The new configuration
uses a separate output directory to avoid automatically resuming an older run.

## Stopping policy

- Evaluate the entire `InclusiveHuman10k_val` split every 2,000 optimizer updates,
  and at the maximum iteration limit. Never use the test split to choose when to stop.
- Select on full-image macro mIoU (0–1 scale), including background label 0.
  Classes with zero union are omitted; invalid ground-truth labels are ignored.
  This monitoring metric is separate from foreground-only or subgroup paper metrics.
- Save every new record to `model_best.pth`, even when the improvement is small.
- Reset patience when mIoU improves by more than 0.001 over the last meaningful
  improvement. Several smaller gains can accumulate to exceed that threshold.
- Stop after five evaluations without meaningful improvement. Do not accumulate
  patience before iteration 10,000. A learning-rate reduction resets the reference
  and patience, giving the lower rate five more evaluations to help.
- The new configuration reduces learning rate at iterations 10,000 and 20,000,
  rather than the old 480,000/639,000 milestones, which early stopping might never
  reach. These are starting settings to tune, not measured optimal values.
- Retain 720,000 iterations as a hard ceiling. Logs show score, best score and
  consumed patience at every validation.

Validation uses deterministic evaluation transforms and no gradient computation,
then restores the model's training mode. It projects and merges instance parsing
predictions with the existing parsing score threshold and overlap ordering.
Images without detections receive background predictions and still count.
Ground-truth semantic PNGs default to the sibling `val_seg` directory, with the
same stems as the images in `val_img`. Missing masks or incomplete coverage fail
the run rather than yielding a misleading score.
The supplied IH-10K configurations explicitly select `val_parsing`, where this
converter writes full-image semantic masks. `GROUND_TRUTH_DIRECTORY` accepts an
absolute directory or one relative to the parent of the dataset image directory.

For distributed training, rank zero evaluates a full, unsharded validation loader
using the unwrapped model. Other ranks wait and receive its score or error;
all ranks apply the same stopping decision. Validation uses one GPU and one image
per batch because the detector drops empty image results from its output list.

## Checkpoints and resuming

`model_best.pth` is the model to use for inference. `model_final.pth` holds the
last training state, which can differ from the best. Iteration checkpoints are
saved before validation to preserve completed updates if validation fails,
then updated after validation with patience and the best score, along with
model, optimizer and scheduler state. The usual
`last_checkpoint` mechanism resumes the latest state automatically.

Resuming a checkpoint already marked as stopped performs no further updates.
To run a new experiment, use a new `OUTPUT_DIR`; changing patience alone does not
clear a completed stop decision. Keep the saved policy settings consistent when
resuming an unfinished experiment.

Configuration keys live under `SOLVER.EARLY_STOPPING`: `ENABLED`, `PATIENCE`,
`MIN_DELTA`, and `MIN_ITERATIONS`. `SOLVER.TEST_PERIOD` controls evaluation cadence.
`GROUND_TRUTH_DIRECTORY` selects the semantic mask directory.
Early stopping is disabled by default for other configurations.

## Verification

```powershell
python -m unittest discover -s tests -p 'test_*.py'
```

Tests use a small CPU training model and real semantic masks/checkpoints. They
check stopping, resume state, learning-rate grace, coverage and missed detections.
A full training run is needed to assess the policy's effect on model quality.
