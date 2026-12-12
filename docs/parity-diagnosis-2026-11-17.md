# Migration discrepancy diagnosis — November 17, 2026

**Status:** Linux repeatability and additional operator checks passed. The
Windows/Linux root cause and strict cross-platform parity remain unestablished.
No numerical correction, tolerance change, study-floor change, or training was
performed. A small discrepancy alone does not establish an implementation bug.

The original failing check remains reproducible from the preserved reports:
absolute common-mIoU difference `0.00015887761629757025` exceeds diagnostic
tolerance `0.0001`. See [the full-set comparison](linux-baseline-validation-2026-11-16.md).
This saved-report check detects the discrepancy but cannot localize its cause.

## Additional checks

Fixed validation IDs **8, 23, 46, 49** were evaluated three times per process
in **two fresh Python processes**. Alternate passes reversed image order.
Captured full-array hashes and samples covered normalized/padded inputs,
backbone features, ROIAlign outputs, parsing/edge logits, resized detection
boxes, scores, and final full-image projected label masks. All captured
values were **bitwise identical**, both between passes and between processes.
No backend precision or determinism settings were changed to obtain this.
This rules out run-to-run variation for this sample, not the entire dataset.

The actual detector uses **multiclass NMS**, which was not covered by the
initial small plain-NMS test. Additional checks now compare both rebuilt
libraries against an independent inclusive-coordinate CPU implementation.
Cases cover 0, 1, 63, 64, 65, 127, 129, and 257 boxes; three labels; unique
scores; and thresholds 0.3, 0.5, 0.7. These exercise the 64-bit suppression
mask boundaries. All passed, including the expected original-index ordering.
Tie-score ordering is not established across platforms by these tests.

Native suite: **3 passed, 52 subtests passed**. Full regression suite:
**29 passed, 58 subtests passed**. Existing ROIAlign output and backward
comparisons continue to pass. No source-kernel modification was warranted
by the observed checks.

Reproduce the repeatability capture from the repository root:

```bash
conda activate aiparsing-rocm
AIPARSING_INCLUSIVE_ROOT="$PWD/InclusiveHuman-10K-aiparsing" PYTHONPATH=. \
python tools/check_inference_repeatability.py \
  --config-file configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_resume39000.yaml \
  --checkpoint checkpoints/InclusiveHuman10k_R50_resume39000/model_0060000.pth \
  --report .runtime/parity-diagnosis/repeatability.json
python -m pytest -q tests
```

Portable [measurement summary](parity-diagnosis-2026-11-17.json). Full local
capture and projected PNGs: `.runtime/parity-diagnosis/` and its
`fresh-process/` directory. Logs: `.runtime/parity-repeatability.log`,
`.runtime/parity-fresh-process.log`, `.runtime/parity-operators.log`, and
`.runtime/parity-regressions.log`.

## What cannot be concluded

Follow-up: [expanded transferred-artifact investigation](parity-artifact-search-2026-11-17.md)
found the original package inventory and historical Windows bytecode, and
tested old image libraries with a Windows-matching JPEG decoder. The fixed
sample's preprocessing and projection match; no final-run Windows prediction
reference or corrective change was identified.

The user confirmed that neither Windows inference access nor saved Windows
per-image predictions are available. Aggregate confusion counts cannot tell
us whether matching individual inputs diverge at image decoding, preprocessing,
convolutions, detection thresholds/order, ROI sampling, or projection. We
cannot prove the discrepancy is ordinary floating-point drift, and cannot
select a corrective change from these observations alone.

[PyTorch's reproducibility documentation](https://docs.pytorch.org/docs/2.9/notes/randomness.html)
states that exact reproduction is not guaranteed across releases or platforms.
That makes a numerical difference plausible, but **does not diagnose this
particular difference**. Windows used PyTorch 1.8.1/CUDA; this Linux environment
uses PyTorch 2.13/ROCm, along with different hardware and dependency versions.

Strict cross-platform resolution would require matched Windows inputs and
intermediate/output captures, or a reproducible independent operator failure.
Neither is currently available. Changing precision, thresholds, or tolerance
until the validation score matches Windows would not establish a root cause.

## Research implication

The measured Linux frozen baseline is available for same-runtime comparisons
with candidate and unchanged-objective control. The original common floor
**0.33997283470317236 remains binding**; the Linux frozen baseline is
`0.3398139570868748`. A candidate must still reach the original floor.
Report the platform discrepancy separately from intervention effects; do not
claim that parity passed or that the Linux baseline met that floor. This is
a proposed way to continue the study transparently, not a user-approved
revision of its acceptance criteria.
