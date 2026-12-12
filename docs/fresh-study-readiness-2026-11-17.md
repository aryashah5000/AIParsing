# Fresh-start study readiness and approved run recipe

**Latest status, November 18:** A provisional allocator workaround completed
880 finite fresh updates and an isolated checkpoint continuation from update
500 through **1051**, ending with a clean saved stop. Final audited candidate
and baseline smokes each completed 41 updates, and the candidate resumed through
46. The full GPU suite passes **57 tests and 62 subtests**. The underlying
corruption mechanism remains unresolved; bounded success does not guarantee
60k-update stability. See [GPU corruption diagnosis](fresh-study-gpu-corruption-2026-11-17.md).

Use the dedicated-stream plan with **both** GPU no-cache environment flags
below for both arms. The flags are part of paired comparison/resume provenance
and are restored by standalone checkpoint evaluation/diagnostics. Start new
study directories; preserve the failed runs. The agreed **60k** budget and
Thursday cutoff are unchanged. At roughly 0.83 seconds/update plus validation,
the pair needs about 31 compute hours; the Wednesday start and daily unavailable
hours make the presentation deadline a material risk. A shorter matched budget
was offered to the user; it has not been assumed or applied.

The following older investigation notes are historical:

**Latest numerical follow-up:** The corrected-box candidate failed at update
461. Layer capture established attention dot-product overflow, reproduced on
CPU and GPU. The mathematically equivalent pre-matmul scaling fix is verified.
The failed checkpoint also has diverged backbone activations. A shared gradient
cap of 10 completed 600 healthy disposable updates and is prepared as an
explicit shared optimizer option in the recommended stabilized launch plan. See
[overflow diagnosis](fresh-study-attention-overflow-2026-11-17.md). Do not
resume the failed run or reuse its output directory under the changed source.

**Current status:** The next combined attempt reached update 36721 and then
hit actual parsing NaNs. Its saved validation scores also exposed stalled
box learning under the inherited GIoU setup. A separate log-IoU recipe and
in-process layer tracing are approved for both members of the matched pair,
starting from the shared fresh initialization. The NaN root cause remains open.
See [detector diagnosis and proposal](fresh-study-detector-diagnosis-2026-11-17.md).

**Update:** The first user-launched attempt hit nonfinite loss before update
268. See [diagnosis and recovery changes](fresh-study-nonfinite-2026-11-17.md).
Its cause remains unestablished. The runner now also checkpoints after update
one and saves recoverable pre-step state plus the exact failing batch on a
numerical guard rejection. Use a new candidate directory for the next attempt;
the original failed run has no resumable checkpoint.

**Second update:** Retry 1 failed at update 901 and successfully saved its
recovery checkpoint and transformed batch. The subsequent
[allocator A/B investigation](fresh-study-allocator-diagnosis-2026-11-17.md)
reproduced a setting-dependent failure; the runner now pins expandable segments
off before PyTorch initialization. The user's supplied terminal settings rule
out that mechanism as the original cause. Their bounded diagnostic completed
900 → 1900 without failure; the original numerical failure remains unresolved.
See the [current diagnostic evidence](fresh-study-inprocess-diagnostic-2026-11-17.md).

The user confirmed the batch-grill study design. Implementation and disposable
benchmarks are complete; the numerical recipe below is proposed for review
before launching either long experiment. The required Friday deliverable is
the unchanged control and combined candidate, with validation-only results.

## What is ready

- Shared R50 ImageNet backbone plus fresh heads, seed 103:
  `checkpoints/fresh_study_seed103/initial_model.pth` (iteration zero, no trained
  IH-10K weights, no optimizer state). SHA-256:
  `8015b02142d091443c19c0eab2dee5a7ed2e284f6343227bebc5338a6a9a4b5f`.
- Converted train/validation data and full training-frequency verification.
  All image-presence counts and pixel totals match the saved Windows record.
  Disability count median is **196.5 training images**. Exact weights, mapping,
  counts, and normalization are saved in
  `InclusiveHuman-10K-aiparsing/annotations/train_ce_weights.json` and the
  [portable verification record](fresh-train-frequency-verification-2026-11-17.json).
  These are full-image frequencies, not sampled-ROI frequencies.
- Baseline defaults preserve the original parsing CE/Lovasz/boundary objective.
  Combined uses weighted-mean CE and coefficients 1.25/.75 inside the original
  global multiplier 2. Boundary, detection, and quality objectives are unchanged.
  The ignored-label and graph-connected empty-target safeguards remain active.
- `tools/run_fresh_study.py` is separate from the legacy trainer. It never
  discovers an old `last_checkpoint` implicitly, requires a nonempty explicit
  plan for long training, and rejects a reused output directory unless
  `--resume` is explicit. A Linux advisory lock prevents simultaneous owners.
- Dedicated sampling RNG and zero loader workers pair the data order and
  augmentation streams. Checkpoints include all Python/NumPy/Torch/CUDA RNG
  states, optimizer, scheduler, iteration, and source/data/config provenance.
  Resume replays indices only before fetching remaining images, preserving the
  saved augmentation state. Code/recipe changes cause resume refusal.
- Full validation saves confusion, group/per-class metrics and observed class
  sets. All evaluation checkpoints are retained. Offline selection waits until
  both runs have completed equal budgets/opportunities, selects the baseline's
  best disability score, and applies its exact common score as candidate floor.
  Feasibility flags and explicit failure are recorded if no candidate qualifies.
- Numerical guards stop before nonfinite optimizer updates. SIGINT/SIGTERM
  requests a checkpointed stop after the current completed update; the plan's
  timezone-explicit deadline also prevents further updates after the cutoff.
  If validation is interrupted, the pre-validation checkpoint preserves updates
  and resume completes the pending evaluation. Hard termination may lose work
  since the last periodic checkpoint.

## Measurements

| Workload | Measured updates | Mean seconds/update | Peak allocated VRAM |
| --- | ---: | ---: | ---: |
| Combined, batch 1 | 40 | 0.5574 | 1.48 GiB |
| Baseline, batch 1 | 40 | 0.5925 | 1.48 GiB |
| Combined, batch 4 | 15 | 2.2688 | 4.58 GiB |

Five disposable warmup updates preceded each measured sample. The batch-one
pair used identical image indices and padded input shapes. Differences this
small are timing variation, not evidence that weighting accelerates training.
Batch four did not materially improve images/second in these samples, so batch
one keeps the first recipe simpler. These are not worst-case memory or
whole-dataset performance guarantees.

The first default-backend runs encountered substantial first-use solver stalls;
batch four spent up to roughly 99 seconds on one update and was stopped.
The study runner explicitly uses and records **`MIOPEN_FIND_MODE=2`** for both
variants. AMD documents this as fast FindDb/immediate solver selection:
[MIOpen environment variables](https://rocm.docs.amd.com/projects/MIOpen/en/docs-7.1.1/reference/env_variables.html).
It is a shared execution setting, not an intervention. Kernels may still need
compilation, and cache state can affect startup cost. No precision reduction
or mixed precision was introduced.

Full frozen-model validation previously took **1,055.46 seconds**. Fresh-model
validation may cost differently as its detection outputs change. The timing
proposal uses that full-set reference and an additional compute margin.

Exact [benchmark summary](fresh-study-benchmark-2026-11-17.json). Detailed local
records are `.runtime/fresh-benchmark-*.json` and corresponding `.log` files.
Batch-four warmup briefly overlapped the regression suite; measured updates
followed that suite. The batch-one comparisons ran without competing GPU tests.

## Approved numerical recipe

Approved [plan JSON](../configs/studies/ih10k_fresh_seed103.no_cache.json):

- **Shared box-regression correction:** log-IoU (`box_loss: iou`) for both
  control and candidate; `trace_numerics: true` retains failure evidence.
- Shared global gradient L2 norm cap **10**; the attention scale is applied
  before matmul. Use new output directories and shared fresh initialization.

- **60,000 updates per variant**, batch one, paired seed 103.
- SGD LR **.001**, momentum .9, weight decay .0001, zero bias decay and bias
  LR factor 2 (the repository's existing optimizer convention).
- Linear warmup over **500 updates**, starting at one-third LR; decay by .1 at
  **40,000 and 50,000 updates**.
- Full validation at **10k, 20k, 30k, 40k, 50k, 60k**; no metric-based early stop.
- Checkpoint every **500 updates**, before every validation, and on clean stop.
- Automatic training cutoff: **Thursday November 19, 8 p.m. EST**.

At the measured batch-one means, both runs plus twelve reference-cost full
validations take about **22.7 compute hours**. At a conservative **.8 s/update**
allowance, the pair takes about **30.2 hours**. Account separately for up to
**five unavailable hours per day**, startup, interruption recovery, and figure/
report preparation. The estimate is not a guarantee. Sixty thousand batch-one
updates is about **8.1 training-set passes**, not demonstrated convergence.

## Validation of the implementation

The full GPU-enabled regression suite passed **34 tests and 58 subtests**.
New tests exercise the actual parsing objective's weighted valid-target
normalization, multiplier isolation, ignored gradients, metadata mapping,
class-weight cap, paired sampler/augmentation/dropout continuation, selection
under an unrounded common floor, and zero-union group reporting.

A four-update real-GPU runner diagnostic stopped after update two, resumed,
recovered pending validation, and matched the uninterrupted sample stream,
input shapes, random states, and one-image diagnostic validation results.
The CPU continuation regression is bitwise exact. GPU training is **not**
bitwise deterministic: resumed versus uninterrupted weights differed by up to
`2.85e-6`; two uninterrupted repetitions also differed, by up to `1.56e-5`.
Those observations support state/stream recovery but do not prove that GPU
training will reproduce bit-for-bit or bound all future numerical variation.
The one-image scores are smoke checks, not research results.
See [resume verification](fresh-runner-resume-verification-2026-11-17.json).

## Launch and resume with the provisional allocator workaround

Run from the repository root with `conda activate aiparsing-rocm`.
Candidate first, then its independent control:

```bash
PYTORCH_NO_CUDA_MEMORY_CACHING=1 PYTORCH_NO_HIP_MEMORY_CACHING=1 \
PYTHONPATH=. python -u tools/run_fresh_study.py --mode train \
  --variant combined \
  --plan configs/studies/ih10k_fresh_seed103.no_cache.json \
  --output checkpoints/fresh_study_seed103/no_cache_combined

PYTORCH_NO_CUDA_MEMORY_CACHING=1 PYTORCH_NO_HIP_MEMORY_CACHING=1 \
PYTHONPATH=. python -u tools/run_fresh_study.py --mode train \
  --variant baseline \
  --plan configs/studies/ih10k_fresh_seed103.no_cache.json \
  --output checkpoints/fresh_study_seed103/no_cache_baseline
```

To recover a stopped run, repeat its exact command with **`--resume`**. Keep
the source, dependencies, plan, initialization and data unchanged. A different
seed requires its own explicit `--initialization` path. To extend beyond the
planned budget later, design a new matched continuation recipe; do not edit
the existing plan and expect a silent resume with different provenance.

After both finish:

```bash
PYTHONPATH=. python tools/run_fresh_study.py --mode select \
  --baseline-history checkpoints/fresh_study_seed103/no_cache_baseline/history.json \
  --candidate-history checkpoints/fresh_study_seed103/no_cache_combined/history.json \
  --report checkpoints/fresh_study_seed103/selection.json
```

The agent's new verification checkpoints are disposable `.runtime` artifacts,
not study results. Earlier failed study runs remain preserved. Test data remains
untouched. Additional seeds, weighting-only/balance-only ablations, and any
optional spatial branch follow the required completed first pair.
