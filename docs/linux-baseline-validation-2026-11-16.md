# Frozen 60k baseline: Linux versus Windows

Full validation on the RX 9070 XT completed successfully: **1,055 images in
1,055.46 seconds (17.59 minutes)**. No training or optimizer updates occurred.
The original checkpoint and Windows reports were preserved.

The results are close but **do not pass the predeclared migration diagnostic
tolerance** for common-class mIoU. The unchanged checkpoint also falls below
the original study's strict common-class floor on this Linux evaluation.
This is a migration discrepancy, not evidence about loss weighting.

| Metric | Windows mIoU (%) | Linux mIoU (%) | Change (percentage points) |
| --- | ---: | ---: | ---: |
| Overall, including background | 21.737345 | 21.728623 | -0.008722 |
| Foreground | 20.555562 | 20.546784 | -0.008778 |
| Common | 33.997283 | 33.981396 | -0.015888 |
| Full disability | 9.557790 | 9.554829 | -0.002961 |
| Prostheses | 5.052085 | 5.053858 | +0.001774 |
| Residual limbs | 15.125772 | 15.126917 | +0.001145 |
| Crutch/wheelchair | 39.101473 | 39.027639 | -0.073835 |

Exact common scores: Windows `0.33997283470317236`, Linux
`0.3398139570868748`. Exact disability scores: Windows
`0.09557789971214262`, Linux `0.0955482900982505`.

Before Linux scores were available, absolute tolerance `0.0001` mIoU
(0.01 percentage points) was recorded for diagnostic comparison. This does
not relax the study's no-decrease common-class requirement. Common differs
by `-0.00015887761629757025`; the other three headline metrics are within
that diagnostic threshold. Neither threshold nor study floor was revised
after observing the result.

## Data consistency and reconstruction

The preexisting Linux dataset under `datasets/InclusiveHuman-10K` uses
separate person masks and different annotation filenames. It was **not** used.
The Windows-converted directory had not transferred, so the current
`tools/convert_inclusivehuman10k.py:convert_split` was run for **validation
only**, from `InclusiveHuman-10K` to `InclusiveHuman-10K-aiparsing`.
The original Linux data was preserved; no test split was read or converted.

The reconstructed validation metadata has the same 62-label order and
1,055 images as the handoff. All 62 ground-truth class pixel totals match
the Windows diagnostic record exactly. The finished confusion matrices
likewise have identical row sums: **3,363,873,415 valid GT pixels**. Both
platforms have the same observed-union classes (61 total, 33 disability),
so class membership in the average does not explain the difference.
These aggregate checks do not prove byte-identical per-image masks.

The confusion matrices differ in 1,212 cells, with total absolute cell
difference 468,576. That is an aggregate count difference, not a count of
individual pixels whose predictions changed. No Windows per-image prediction
artifacts were available for direct comparison. The largest per-class IoU
shifts include crutch (-0.145572 pp), right hand (-0.108184 pp), and right
upper arm (-0.090363 pp). This does not identify a numerical root cause.

## Reproduction and artifacts

Activate `aiparsing-rocm`, build operators as described in
[linux-rocm-environment.md](linux-rocm-environment.md), then run from the repo:

```bash
AIPARSING_INCLUSIVE_ROOT="$PWD/InclusiveHuman-10K-aiparsing" PYTHONPATH=. \
python -u tools/validate_checkpoint.py \
  --config-file configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_resume39000.yaml \
  --checkpoint checkpoints/InclusiveHuman10k_R50_resume39000/model_0060000.pth \
  --report checkpoints/linux_baseline_60000/validation_0060000_grouped.json \
  --inclusive-groups
```

Machine-local artifacts: `checkpoints/linux_baseline_60000/` contains the full
Linux report, confusion matrix, comparison JSON, and provenance with hashes of
the source/reconstructed annotations, converter, config, and evaluator. Log:
`.runtime/linux-baseline-validation.log`.

Portable copies:

- [Exact metric and per-class comparison](linux-baseline-comparison-2026-11-16.json)
- [Provenance](linux-baseline-provenance-2026-11-16.json)
- Linux confusion matrix: `linux-baseline-confusion-2026-11-16.npy`

## Implication for the pilot

Follow-up: [November 17 diagnosis](parity-diagnosis-2026-11-17.md) establishes
bitwise repeatability on a fixed Linux sample and additional multiclass NMS
reference checks. Windows per-image artifacts and inference access are
unavailable, so the cross-platform cause remains unestablished.

The runtime and full evaluator work, but strict baseline parity is unresolved.
Investigate numerical/operator/detection differences before attributing small
gains to the intervention. Compare future candidate/control runs against the
frozen checkpoint evaluated on the same Linux stack, while retaining the
original Windows score and agreed common-class floor explicitly. Adopting a
different study floor would require a separate user decision; none was made.
