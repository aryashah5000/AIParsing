# Preliminary candidate results — November 19, 2026

Status: candidate complete; matched unchanged-objective control pending. No
intervention improvement claim is supported yet. Test remains reserved.

## Question and method

Can disability macro mIoU improve without decreasing common macro mIoU?
Both arms start from identical seed103 ImageNet-R50/fresh-head weights, with
60k batch-one updates and full validation every 10k. Candidate uses capped
disability image-frequency weights in CE, CE multiplier 1.25 and Lovasz .75.
Boundary and detection objectives are shared. See the fresh-study design.

## Candidate validation trajectory

| Updates | Overall (%) | Common (%) | Disability (%) | Prosthesis (%) | Residual (%) | Aids (%) |
| --- | --- | --- | --- | --- | --- | --- |
| 10000 | 13.2632 | 22.7021 | 3.1260 | 2.1785 | 0.6515 | 23.9200 |
| 20000 | 17.2680 | 29.4512 | 5.0014 | 3.4010 | 4.3157 | 26.1486 |
| 30000 | 20.3972 | 33.3907 | 7.5342 | 4.2174 | 9.7688 | 36.7388 |
| 40000 | 21.0282 | 35.2110 | 7.2263 | 5.1286 | 7.3341 | 30.9184 |
| 50000 | 25.6147 | 40.7311 | 11.1454 | 6.4752 | 17.0069 | 41.4061 |
| 60000 | 26.3506 | 41.8547 | 11.5856 | 6.8508 | 17.7733 | 41.2847 |

60k is the candidate’s highest disability score among its scheduled checkpoints.
Final study selection awaits the control’s best disability checkpoint and its
exact common score as the candidate floor. The live demo currently uses the
60k candidate, explicitly labeled as a candidate.

## Limits and next work

Single seed, finite budget, no convergence or significance claim. Zero-union
classes are omitted; report observed class sets from the saved JSON. The
one-person-per-image conversion and unverified official split parity limit
paper comparisons. Runtime experienced host OOM and intermittent ROCm numerical
corruption; successful recoveries do not establish long-run numerical reliability.

For Friday, demonstrate live image upload and the frozen validation examples;
retain the saved offline fallback. Next week: finish the matched comparison,
then prioritize additional paired seeds and the agreed weighting-only and
balance-only ablations as time permits. Keep validation-driven revisions labeled
exploratory and reserve test for a finalized comparison.
