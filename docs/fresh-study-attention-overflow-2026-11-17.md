# Reproduced update-461 failure: attention overflow and training divergence

## Captured failure and reproducible cause

The corrected-box-loss candidate `box_iou_combined` stopped before update 461,
preserving update 460. Its CPU loss copies confirm real parsing NaNs.
Classification loss had already jumped to approximately 20 before the stop.
Keep these checkpoints as diagnostic evidence, not a healthy starting point.

Layer tracing located the first retained nonfinite output at
`ParsingHead.Head.feat.0.out`. Its input was already entirely NaN; its weights
and bias were finite. The preceding theta, phi and g convolution outputs were
finite. The exact batch now reproduces this failure after process restart.

The attention input is finite but reaches **2.17685e20**. CPU and GPU float32
both overflow in `theta @ phi`; float64 on both devices remains finite.
The float64 scaled score reaches **2.52307e38**, while the unscaled dot product
exceeds float32's representable range. Softmax cannot recover from those
nonfinite scores. This establishes the immediate cause of this captured crash;
it does not prove that every earlier intermittent failure had the same cause.

## Arithmetic correction

`models/ops/nonlocal2d.py` now applies the existing `dim_inner ** -0.5` factor
to theta **before** matmul, rather than to its result. This preserves the
attention formula and temperature while avoiding this intermediate overflow.
No branch, channel count, loss coefficient or selection threshold changes.

The regression test first failed on the original implementation. It now passes
against a float64 reference with finite large inputs whose unscaled dot
product overflows. A second test verifies ordinary forward values and input/
parameter gradients against the original formula in float64. The exact saved
full-model batch is finite in three replays after the fix.

## Separate evidence of diverged training

The arithmetic fix does not make the failed checkpoint healthy. On the same
saved image, initial versus update-460 feature maxima were:

| Feature | Initialization | Update 460 |
| --- | ---: | ---: |
| Backbone layer 2 | 16.39 | 5.11e8 |
| Backbone layer 3 | 16.71 | 1.42e14 |
| Backbone layer 4 | 44.47 | 1.88e19 |
| Parsing context output | 5.69 | 2.18e20 |

Stem and layer 1 are frozen and unchanged. The classifier's maximum weight
reached 49.69. These observations motivate limiting optimizer updates as well
as correcting attention arithmetic. They do not identify which particular
earlier update initiated the divergence.

Native focal-loss gradients were also compared with a stable PyTorch-autograd
reference for random logits at scales 1, 10 and 100. Maximum gradient error was
below 1.5e-6. At extreme logits, its existing forward clamp differs from the
unclamped reference; that finding does not establish a faulty gradient kernel.
No native operator, ROCm install or global environment was changed.

## Shared stabilization support

The runner now records the **pre-clipping global L2 gradient norm** each step
and rejects a nonfinite computed norm before optimizer.step(), using the same
recoverable error path as loss/gradient guards. A plan may explicitly set a
finite positive `max_grad_norm`; absent/null retains unclipped updates.
The bounded numerical diagnostic also reads this field from its source plan.

`configs/studies/ih10k_fresh_seed103.box_iou_stable.proposed.json` prepares
`max_grad_norm: 10.0` for both control and candidate, retaining the shared
initialization, log-IoU box loss, tracing, LR schedule, update budget and
validation opportunities. This is an explicit shared optimizer safeguard;
it is not part of the CE-weighting/balance intervention and is not a proven
cure for all possible long-run instability. The earlier plans are preserved.

The failed update-460 state is not silently resumed under the changed source
or optimizer recipe. Neither clipped nor unclipped diagnostic weights are
study results. Long study launches remain with the user.

## Verification

- Full suite: **44 tests and 58 subtests passed**.
- Actual runner tests verify clipping precedes the optimizer, disabled clipping
  preserves the expected update, and nonfinite global norms stop before update.
- One-step actual control/candidate plan smoke runs have identical comparison
  signatures and both record `max_grad_norm: 10.0`.
- The exact originally failing full-model batch is finite after the fix.
- Disposable fresh-start diagnostics observe uncapped gradients and test a
  cap of 10; see the portable measurement record for their completed bounds.

The capped fresh-start diagnostic completed **600 updates** without a numerical
failure. At update 600, classification loss was 0.2232 and box loss 0.6148;
its attention input maximum was 14.48. The 600-step trajectory retained ordinary
activation magnitudes. This is bounded diagnostic evidence, not proof of
validation quality or long-run stability. The user was asked whether to adopt
the cap for both study members; the arithmetic fix is independent of that choice.

The arithmetic-fix-only diagnostic was also finite: 400 fresh updates followed
by a separately restarted 200-update continuation reached update 600. Therefore
the cap has not been demonstrated necessary to pass this bounded check; it is
an additional shared optimizer safeguard motivated by the original diverged
trajectory. The two diagnostics are not a controlled generalization study.

Portable measurements: [JSON record](fresh-study-attention-overflow-2026-11-17.json).

Raw evidence, scripts and logs: `.runtime/nonfinite-461/`. Source study
checkpoint and layer capture: `checkpoints/fresh_study_seed103/box_iou_combined/`.

## Stabilized launch

The user requested the command following the shared-cap recommendation. The
finalized launch plan is `configs/studies/ih10k_fresh_seed103.box_iou_stable.json`,
identical to the reviewed proposal. Both members use cap 10 and the attention
arithmetic fix. Start fresh in `box_iou_stable_combined`, followed by
`box_iou_stable_baseline`, under `checkpoints/fresh_study_seed103/`. The user
runs long training; no replacement long run has been launched by the agent.
