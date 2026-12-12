# Update 36722: detector learning stalls; NaN cause remains unresolved

## Preserved study evidence

`checkpoints/fresh_study_seed103/combined_retry2` stopped before update 36722.
The recovery checkpoint represents completed update **36721**. CPU copies
confirm genuine NaNs in all four parsing losses and total; the three detection
losses remained finite. The failing image was index 2044,
`LDBodyParsing_002902.jpg`. The failed update was not applied.

Ten fresh-process forward replays and 100 full-step replays, alternating
small-allocation NaN poisoning, were finite. These do not establish a fix.
The original transient failure is not reliably reproducible after restarting.
Do not attribute it to the box-loss finding below or to the previously ruled
out inherited expandable allocator setting.

## Separate detector problem

All three recorded full-validation evaluations were nearly background-only.
At 30000 updates, common mIoU was 0.00001553445 and disability mIoU was
0.00000169678 (fractions, not percentages). Box regression loss remained near 1.

On the recovered batch, positive locations predicted left/top/right/bottom
distances of 0.99–1.71 pixels (median 1.22), while targets required
254.26–445.57 pixels (median 324.62). Target construction and decoding both use
pixel distances. Detector weights changed from initialization; they were not
frozen. The measured maximum bbox-convolution weight gradient was 1.11e-5.

The study inherited `LOC_LOSS_TYPE: giou` from the resume-39000 template.
Fresh exponential box heads start with distances around 1 pixel. For a tiny
prediction contained within a large target, GIoU provides a very weak scale
gradient. This is a poor starting recipe here, not evidence that GIoU is an
incorrect implementation generally.

### Controlled diagnostic comparison

The same nine positive-location feature patches, target boxes, current box
weights and SGD settings were used in both cases. Cached-feature predictions
were checked against the real GPU head before the comparison. Only the box
loss changed. These are disposable diagnostic updates, not study training.

| Box loss | Median distance initially | After 100 updates | After 500 updates |
| --- | ---: | ---: | ---: |
| Inherited GIoU | 1.2203 px | 1.2209 px | 1.2234 px |
| Existing repository log-IoU (`iou`) | 1.2203 px | 336.14 px | 301.35 px |

Log-IoU's initial maximum weight gradient was 0.735, compared with 1.11e-5
under GIoU. The fixed-feature fit establishes the weak-gradient mechanism;
it does not predict validation quality or generalization.

A separate fresh combined-model probe completed 300 full updates using
log-IoU and LR 0.001 with no LR warmup. Box loss fell from 11.88 at update 1
to 2.47 at 100 and 0.81 at 300. No numerical guard failed. This verifies that
the full model can learn boxes with the proposed loss; it is not a matched
study comparison or proof that the intermittent NaN is fixed. No probe
weights were saved as a study candidate.

## Approved shared correction

The user approved this correction and restarting both runs from the shared
fresh initialization. The finalized plan is
`configs/studies/ih10k_fresh_seed103.box_iou.json`, copied without changes from
the reviewed proposal. It explicitly sets
`box_loss: iou` and `trace_numerics: true`. The original plan is unchanged.
The runner reads the box loss from a training plan; it rejects training CLI
overrides. Benchmarks accept `--box-loss`. A plan omitting the new fields
retains the original box loss and disables tracing.

Both control and combined candidate must receive the same box correction,
tracing, initialization, data stream, optimizer/schedule, budget and validation
opportunities. The experimental difference remains parsing CE weighting and
CE/Lovasz balance. The approved plan starts both from the shared ImageNet-plus-
fresh-heads initialization; it does not silently adopt the failed 36721-step
candidate as a corrected study run. Keep its checkpoints and metrics as
evidence of the failed starting recipe.

Optional layer tracing retains detached references to leaf-module inputs and
outputs until the step succeeds or fails. It adds no per-layer GPU reductions
or host synchronization, but retention affects allocation lifetimes, memory
use and potentially timing. In-place operations can alter aliased values.
On guard rejection the runner writes `layer_trace.json` and, if present,
`first_nonfinite_module.pth` with inputs, outputs and module state. Existing
CPU loss evidence, failing-batch capture and recovery remain enabled. Tracing
does not retry, skip or suppress a failed update.

## Verification

- Full suite: **39 tests and 58 subtests passed** after the runner/trace changes.
- Actual control plan: one disposable update, clean stop, `box_loss=iou`, trace on.
- Actual combined plan: injected NaN on step 2 identified
  `ParsingHead.Output.parsing_score_lowres`, retained update 1, and stopped.
- Both plan smoke runs have identical comparison signatures.
- `git diff --check` passes.

Portable measurements: [JSON record](fresh-study-detector-diagnosis-2026-11-17.json).
Diagnostic scripts/logs: `.runtime/nonfinite-36722/`. No replacement long
study has been launched. The next real failure needs evidence from its own
process; no deterministic regression test for the original NaN exists yet.
