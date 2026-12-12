# Revised study direction: matched fresh starts

**November 19 demo update:** The combined candidate completed 60k; the control
is still pending. User approved overnight control training and prioritized
a Mac browser demo backed by the Linux GPU through Tailscale. See
[live demo and revised cutoff](live-demo-2026-11-19.md).

**Runtime update, November 18:** Follow the allocator-workaround commands in
[fresh study readiness](fresh-study-readiness-2026-11-17.md#launch-and-resume-with-the-provisional-allocator-workaround).
Both arms require both no-cache flags and the dedicated-stream plan. The
underlying GPU corruption is unresolved despite bounded successful diagnostics;
see [current evidence](fresh-study-gpu-corruption-2026-11-17.md). Study budget,
selection rules and deadline remain as agreed pending any explicit revision.

On November 17 the user redirected the study away from fine-tuning the 60k
checkpoint. Compare the proposed adjustment with an unchanged-objective
baseline from fresh initialization, assess validation mIoU, continue promising
methods with controlled ablations, and revise unsuccessful methods.

The 60k checkpoint and migration measurements remain historical artifacts.
Windows/Linux numerical equality is no longer the prerequisite for comparing
new methods on the same Linux runtime. Its cause remains unestablished; this
change of study direction does not establish cross-platform parity.

## Confirmed decisions

1. The user selected an ImageNet-pretrained R50 backbone with freshly
   initialized FPN/detection/parsing heads. A cached
   `/home/arya/.torch/models/R-50.pkl` is available for verification.
2. The user explicitly selected the equally trained fresh, unchanged-objective
   IH-10K baseline as the common-class reference. This **replaces** the old
   absolute common floor `0.33997283470317236` for the new study.

Both decisions were confirmed on November 17. The original absolute floor and
60k fine-tuning comparison remain historical, not launch/selection requirements
for this new experiment.

The subsequent batch-grill interview was explicitly confirmed by the user.
Friday requires the unchanged control and a combined **class-weighted CE +
changed CE/Lovasz balance** candidate. The spatial branch is optional. The
presentation is **Friday November 20 at 9 a.m. EST**, with validation results
only; test stays reserved. Allow **five hours of GPU unavailability per day**.

Backbone loading was verified against the actual repository loader: all 159
non-running-stat backbone state entries load exactly, 106 identity running-stat
buffers implement the Caffe2 affine-normalization representation, and all 133
non-backbone entries remain freshly initialized. See
[verification and weight checksum](fresh-backbone-verification-2026-11-17.json).
No trained IH-10K weights or optimizer state were loaded for this check.

## Controlled first comparison

- Retain the same R50 architecture, 62 labels, train/validation split,
  streaming evaluator, preprocessing, and reporting conventions.
- Save one exact initialized model state per paired seed. Start baseline and
  candidate independently from that same state at iteration zero, with fresh
  optimizer/scheduler states and separate unused output directories. Prevent
  an old `last_checkpoint` marker from overriding the intended initialization.
- Baseline: existing unweighted parsing CE + Lovasz + boundary objective.
- Candidate: the already agreed disability image-frequency weighting
  applied to parsing CE, plus fixed CE multiplier **1.25** and Lovasz
  multiplier **0.75**, from the first update. Thus the parsing objective is
  `2 * (1.25 * weighted_CE + 0.75 * Lovasz + boundary_CE)`.
  No new branch or distillation is required for Friday.
  For the 34 disability classes, use
  `clamp(sqrt(median_disability_image_count / class_image_count), 1, 3)`.
  Common/background weights stay 1. Weighted-mean CE divides by the sum of
  valid target-class weights; retain ignore 255, empty-target handling,
  safeguards, and all global multipliers. Lovasz's definition is unchanged,
  but its coefficient changes as specified above. Boundary loss is unchanged.
- Pair seeds, sample order, augmentations, update counts, optimizer settings,
  LR schedule, evaluation intervals, and hardware/software. Start candidate
  first as previously agreed, then its independent unchanged-objective control.
- Headline remains full disability macro mIoU with common macro mIoU reported
  alongside it. Include prosthesis, residual-limb, wheelchair/crutch, overall,
  and per-class results. The user has not requested a switch to overall mIoU
  as the selection target. Success means higher disability mIoU without lower
  common-class mIoU than the paired fresh baseline at a matched update budget.
  Do not claim success from rounded scores. Both get the same update budget
  and evaluation opportunities, without metric-based early stopping. Select
  the baseline's highest disability-mIoU checkpoint, then the candidate's
  highest disability-mIoU checkpoint whose common score meets that selected
  baseline's common score. Exact ties select the earlier checkpoint. Retain
  all group/per-class results and candidate feasibility flags.

## Screening, continuation, and ablation

Training throughput has now been measured; the numerical recipe below is
proposed for review before a long run. A
very short fresh-start run may not learn rare classes yet; lack of an early
gain is not proof that a method fails at full training. Predeclare comparison
budgets and checkpoints rather than stopping variants opportunistically.

After the required combined/control pair, prioritize an additional paired seed
if promising and practical. The agreed component ablation order is
**weighting-only, then balance-only**; the existing control can be reused only
under the same initialization/seed/training recipe. Compare combinations and
removals from the same initialization. Do not apply a new component to an already
trained candidate and call its gain an ablation without accounting for the
extra updates and changed starting weights.

If continuing a promising candidate from a checkpoint, continue its matched
control to the same total budget. Repeat promising comparisons with additional
paired seeds as practical. Revision after examining validation is exploratory;
keep a record of those decisions. Do not make significance or convergence
claims from one early seed.

## Time and data gates

The existing training cutoff remains Thursday November 19, 8 p.m. EST unless
the user changes it. Full fresh training plus revisions/ablations may exceed
that budget; measure and report what actually completes.

Measured batch-one means are approximately **0.56 s/update combined** and
**0.59 s/update baseline**, from paired 40-update measured samples after five
warmup updates. These are short benchmarks, not whole-run guarantees.
The measured full frozen-model validation is
about 1,055 seconds. For N updates and K full validations, a paired comparison
costs approximately `2 * (N * seconds_per_update + K * 1055)` seconds, excluding
startup/checkpoint overhead. Reusing evaluation every 2,000 updates in a 60k
run would cost about 8.8 hours of validation per variant alone. Design the
schedule after measuring throughput instead of inheriting the resume config.

Both train and validation are now reconstructed under
`InclusiveHuman-10K-aiparsing`. All 7,388 training images' class image counts
and pixel totals exactly match the Windows diagnostic record. Metadata order
matches validation. See [frequency verification](fresh-train-frequency-verification-2026-11-17.json).
Do not substitute the older per-person Linux conversion. No test data was used.

## Prepared implementation and approved numerical recipe

The configurable weighted objective and standalone study runner are implemented.
The exact shared iteration-zero state is saved at
`checkpoints/fresh_study_seed103/initial_model.pth`. The earlier combined run
failed after update 36721 and exposed stalled box learning. Its artifacts
remain preserved; see the [diagnosis](fresh-study-detector-diagnosis-2026-11-17.md).

Approved corrected recipe: [seed103 JSON](../configs/studies/ih10k_fresh_seed103.box_iou.json).
Both members start from the shared fresh initialization and use log-IoU box
regression plus layer tracing. The CE weighting/balance comparison is unchanged.
It specifies batch 1, 60k updates per variant, LR .001, linear 500-update
warmup, LR decays at 40k/50k, full validation at 10k intervals including 60k,
and checkpointing every 500 updates. The optimizer is unchanged SGD with
momentum .9, weight decay .0001 (bias decay 0, bias LR factor 2).

See [implementation, benchmark, and launch instructions](fresh-study-readiness-2026-11-17.md).
The budget is roughly 23 compute hours for the pair at measured speed or
30 hours at a conservative .8 seconds/update allowance, including twelve
full validations at the measured reference cost. Daily downtime is additional.
Sixty thousand batch-one updates is about eight passes through training data,
not a convergence claim or a reproduction of a 75-epoch paper schedule.
