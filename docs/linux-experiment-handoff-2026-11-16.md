# AIParsing Linux handoff — agreed disability-mIoU improvement study

Written November 16, 2026. Read this before continuing work. All paths below are repository-relative unless stated otherwise.

**November 17 update:** The user redirected the next comparison to matched
fresh initialization instead of fine-tuning from 60k. See
[the revised study direction](fresh-initialization-study-2026-11-17.md).
The user confirmed an ImageNet-pretrained R50 backbone with fresh heads and
the equally trained fresh baseline as the common-class reference, replacing
the old absolute floor for the new study. Preserve this handoff as historical
context rather than launching its superseded 60k pilot automatically.

## Immediate instruction to the next agent

The user has completed a grilling interview and explicitly confirmed the shared plan below. They then requested this handoff because they may resume on Linux tomorrow. Continue from this agreement; do not restart the interview or ask for approval of the same plan again. Discover the Linux environment, prepare migration, and make the agreed first pilot concrete. Ask only for genuinely missing decisions. No model changes or experiment training were launched in this conversation; only read-only diagnostics and this documentation were produced.

The user is doing research for a paper, not merely building a demo. They want a report and professor demo by Friday November 20. The precise Friday presentation/submission time remains unknown. Agreed training cutoff: **Thursday November 19, 2026, 8 p.m. America/New_York (EST)**. Total provisional study budget: one week, existing machines only, zero paid compute. Do not assume all main experiments can finish in that week; measure throughput and prioritize.

## Hardware and migration

- Current source workspace: `C:\Projects\AIParsing`, Windows PowerShell.
- Old training laptop: RTX 3080 Laptop GPU, 8 GB VRAM, 16 GB system RAM. It will NOT remain available for training through Friday.
- New preferred training target, accessible November 17: **Ubuntu, AMD RX 9070 XT, 32 GB system RAM, Ryzen 7 9800X3D**. Ubuntu version, kernel, GPU driver, ROCm installation, disk capacity, remote access, and actual throughput have not been inspected.
- Mac: user confirmed **M5 Pro, 48 GB RAM, macOS Tahoe 26.6**. Use initially for writing the report and displaying saved comparisons, not as the primary training migration target.
- User plans to transport checkpoints via Google Drive. No upload was performed or authorized as an external tool action here. Local transfer preparation is in scope; do not assume checkpoints alone are sufficient.
- AMD officially lists RX 9070 XT Linux ROCm support. Hardware support does not prove this old repository works unchanged. Check exact supported OS/ROCm/PyTorch combinations at migration time:
  - https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html
  - https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html
  - https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html
- Mac PyTorch GPU execution uses MPS: https://docs.pytorch.org/docs/main/notes/mps.html

### Native-operator compatibility is the critical migration gate

The working Windows environment is Python 3.7.12, PyTorch 1.8.1+cu111, torchvision 0.9.1, CUDA 11.1 with locally rebuilt extensions. See `docs/cuda111-environment.md`. Windows `.pyd` files and the Windows environment cannot be copied into Linux/macOS as working binaries.

Active pooling imports custom ROIAlign through `maskrcnn_benchmark/utils/poolers.py` -> `maskrcnn_benchmark/ops/roi_align.py` -> `models.ops._C`. `models/ops/csrc/ROIAlign.h` supports CUDA forward/backward and CPU forward, but explicitly has no CPU backward and no MPS dispatch. Custom NMS also uses `maskrcnn_benchmark._C`. Both extension families need a compatible rebuild/port or verified replacements on ROCm. Do not assume ROCm's PyTorch CUDA-like API automatically ports custom kernels. Conversely, do not assume every CUDA use needs replacement: focal loss has a Python non-CUDA fallback.

Replacing operators can change numerical behavior (ROI alignment, sampling, NMS order, etc.). Verify semantic/numerical parity rather than silently treating a migration change as an experimental improvement. No portability solution has yet been selected or implemented.

## Research question and settled study structure

Goal: **increase full disability-related class macro mIoU without decreasing common-class macro mIoU**. Full disability mIoU is primary because the user wants to align the headline metric with IH-10K's reported grouping. Prostheses are the substantive research focus, but do NOT replace the headline metric with prosthesis-only mIoU. Report prosthesis, residual-limb, wheelchair, and crutch breakdowns as supporting results. Keep all 62 parsing labels.

Two stages in the SAME research study:

1. **Screening/revision:** fine-tune independently from the shared 60,000 checkpoint. Compare interventions against both the frozen checkpoint and an equal-budget unchanged-objective fine-tuning control. Determine whether improvements exceed the benefit of extra training, revise methods, and screen combinations.
2. **Main results:** after screening/revision, train the strongest method and baseline from the same original initialization under matched conditions, with additional seeds where practical. Original initialization likely includes a pretrained backbone, but the exact original initialization artifact/recipe has NOT been established. Do not call fine-tuning evidence proof of superiority across full training.

The user initially requested the combined improvements FIRST for Friday, then ablations. During the interview they agreed to retain the current CE/Lovasz balance, defer the spatial branch, and defer teacher preservation. Therefore the current first candidate is deliberately **weighting-only**, plus the unchanged-objective control. Do not interpret the original combined-first request as permission to invent extra components. Once multiple interventions are justified, run the strongest proposed combination first and then ablate it within the budget.

### Acceptance and selection

- Frozen reference: `checkpoints/InclusiveHuman10k_R50_resume39000/model_0060000.pth`.
- Common-class floor: **0.33997283470317236**, using the unrounded score. No allowed point-estimate decrease.
- Frozen full disability mIoU: **0.09557789971214262**.
- Candidate checkpoint selection: highest **full disability mIoU among evaluated checkpoints meeting the common-class floor**. Existing highest-overall-mIoU selection does not implement this requirement.
- If no checkpoint meets the floor, report failure to satisfy the objective; keep the frozen baseline for comparison. Never conceal this by only showing a successful image.
- Any positive disability improvement satisfying the floor can be promising screening evidence. No minimum percentage-point gain was required. Small single-seed changes are preliminary, not established reliable gains.
- Supporting prosthesis results must be visible; a gain driven only by aids would not substantiate a prosthesis-improvement claim. Exact subgroup minimum-gain thresholds were not set.
- All screening variants get identical fixed update budgets, LR schedules, evaluation intervals, and paired random seeds/data order where practical. Run the candidate first; control starts independently from 60,000, never from candidate weights.
- Start with one paired seed. Repeat promising comparisons before main research claims.
- Exact update count, LR, optimizer/momentum-state reset policy, evaluation interval, seed, and parity tolerance remain to be specified after inspecting checkpoint state and Linux runtime. Do not silently interpret an iteration-60,000 resume as the total budget for the new run.

## First intervention: exact agreed weighting rule

Measure `n_c` = number of training images containing label c. Let `m` be the median of these counts over **all 34 disability classes**. For disability classes:

```text
w_c = clamp(sqrt(m / n_c), min=1, max=3)
```

All common classes and background keep weight 1. Every class has positive training support, so no zero-count division issue exists in the measured dataset. Use metadata label order, not a guessed alphabetical mapping.

Apply this class-weight vector to **parsing multiclass CE only**, using weighted-mean reduction (the sum of weighted valid-pixel losses divided by the sum of target-class weights for those valid pixels). Preserve ignore-label handling (255), existing numerical safeguards, and existing empty-target behavior. Keep Lovasz and boundary losses unchanged. Preserve current global multipliers. This is an experimental starting rule, not a claimed optimal weighting law. Weighting only changes the objective; wheelchair/crutch classes remain predicted and evaluated.

Record the exact resulting vector, counts, metadata mapping, normalization, and config in each run's provenance. This weighting is NOT yet implemented. Effective ROI frequencies differ from the full-image statistics used to define it; document that limitation.

## User's original ideas and current disposition

1. Upweight disability losses: accepted as the first pilot, refined into the capped image-frequency rule above.
2. Reduce Dice/increase CE: factual correction — there is NO Dice in the active parsing objective. It is CE + Lovasz-Softmax + binary edge CE. User agreed to retain their balance initially and treat changing it as a later independent experimental factor, with direction chosen from evidence.
3. New auxiliary person-shape/relative-position branch fused with parsing: deferred until after first comparison. The model already has supervised boundaries and context. Any new branch requires a distinct target and a mechanism that avoids hallucinating prostheses merely from anatomical position. No architecture/target/fusion design selected.
4. Common-class teacher/distillation preservation: investigated as a possible safeguard, but user agreed to defer it unless weighting causes common mIoU degradation. No teacher loss selected or implemented; it adds compute and may preserve baseline errors.
5. Sampling or other interventions: not selected. Recommend based on diagnostics/research rather than adding complexity to look like a paper.

Relevant primary research already checked:
- Lovasz-Softmax optimizes an IoU surrogate; this does not guarantee any particular balance is best here: https://openaccess.thecvf.com/content_cvpr_2018/html/Berman_The_LovaSz-Softmax_Loss_CVPR_2018_paper.html
- Class-balanced effective-number weighting (background reading, NOT the agreed formula): https://openaccess.thecvf.com/content_CVPR_2019/html/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.html
- Learning without Forgetting (possible later preservation background): https://arxiv.org/abs/1606.09282

## Existing model and loss facts

- Model/checkpoint architecture: standard ResNet-50, 62 parsing outputs, not the earlier local ResNeXt-101 setup.
- Parsing CE is currently unweighted. Parsing CE, Lovasz, and boundary CE each get `AIParsing.LOSS_WEIGHT=2.0`; trainer sums returned losses. See `maskrcnn_benchmark/modeling/roi_heads/parsing_head/loss.py`, `maskrcnn_benchmark/engine/trainer.py`.
- Lovasz defaults to averaging classes present across the ROI batch; it is not identical to pixel-averaged CE (`maskrcnn_benchmark/layers/lovasz_losses.py`).
- Boundary CE dynamically balances edge/nonedge when both are present. Shared parsing features feed 62-class logits and two-class boundary logits (`parsing_head/outputs.py`).
- ParsingIoU quality branch is enabled with detached per-ROI mIoU target and L2 loss, default separate weight 1.0. Do not confuse it with Lovasz.
- Existing PGEC multiscale context and nonlocal block are in `parsing_head/heads/context_heads.py`.
- FCOS contributes focal classification, GIoU box regression, centerness BCE. No detection-loss changes authorized for first pilot.
- Current R50 resume config: `configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_resume39000.yaml`; 256x256 ROI outputs, 16 ROIs/image, image batch size 1, LR .001, validation every 2,000 updates. Old milestones `(369400,492532)` exceed its 60,000 ceiling; do not blindly reuse them for a short pilot.

## Data, evaluation, and diagnostic findings

Converted dataset: `InclusiveHuman-10K-aiparsing/annotations/{train,val,test}.json` and referenced images/masks. Counts: **7,388 train / 1,055 validation / 2,112 test**. Split filenames do not overlap; subject independence/visual duplication was not established. Original source release annotations are absent locally, so exact official split provenance remains unverified.

User explicitly states test has NOT been used to evaluate models or guide decisions. Use train for learning/statistics; validation for screening, hyperparameters, checkpoint selection, and demo selection; reserve test for the finalized comparison. Do not use test for the migration parity set.

Conversion confound: `tools/convert_inclusivehuman10k.py` produces one person annotation/bounding box per image spanning all foreground source regions plus a semantic mask. It does not reconstruct separate people in multiperson images. Do not quietly alter this conversion in the first pilot. Report this limitation when making paper comparisons.

Evaluation: streaming full-image semantic confusion after projecting/merging instance predictions. Rows=GT, columns=prediction. Overall monitoring mIoU includes background; common/disability groups exclude it. Taxonomy: 27 common + 34 disability + background. Zero-union classes are omitted by the current evaluator. Keep conventions identical across runs and report the evaluated class set; baseline disability averages 33 observed-union classes. A class absent from GT that gains false-positive predictions can acquire nonzero union and enter the average; do not silently change that policy or claim fixed-class comparability without explaining it.

Frozen 60k scores:
- Overall including background: 0.21737344789083002.
- Foreground: 0.20555562045810608.
- Common: 0.33997283470317236.
- Full disability: 0.09557789971214262.
- Prosthesis-only: about 5.0521%; residual: 15.1258%; crutch/wheelchair together: 39.1015%.

### Completed diagnostics (no training/inference)

Full train-mask scan used NumPy/PIL, all 7,388 masks, 211.6 seconds. IDs verified 0–61; mapping from `categories[0].parsing` in train JSON, asserted identical to val. Every class has training support. These are image-presence counts, NOT verified per-person instance counts.

| Group | Training pixels | Share of all raw pixels | Per-class image counts |
| --- | ---: | ---: | ---: |
| Background | 20,330,238,285 | 82.9548% | 7,388 |
| Common | 3,759,536,485 | 15.3403% | 67–6,264 |
| Prostheses | 211,572,722 | 0.8633% | 8–1,393 |
| Residual limbs | 89,330,530 | 0.3645% | 221–454 |
| Crutch/wheelchair | 116,926,436 | 0.4771% | 359–527 |

Full disability raw pixel share: 1.7049%. Examples: left-upper-arm cosmetic prosthesis 8 images; left-upper-arm functional 10; right-upper-arm cosmetic 14; left-thigh cosmetic 14; right-upper-arm functional 16; right-thigh cosmetic 16.

Baseline confusion findings:
- 13 prosthesis classes with validation GT receive zero predictions.
- Left/right thigh functional prostheses receive zero predictions despite 191/202 train images and 5.22M/7.18M train pixels. Extreme rarity alone is insufficient explanation.
- 41.5695% of all prosthesis GT pixels become background; these account for 50.7730% of misclassified prosthesis pixels.
- Exact-class correct assignments cover 18.1267% of prosthesis GT pixels.
- Other major destinations among WRONG prosthesis pixels: right-calf functional prosthesis 8.24%, pants 7.78%, upper-clothes 6.36%, left-calf functional prosthesis 5.18%.
- Left-upper-arm cosmetic prosthesis has zero validation GT and zero predictions, and is omitted. All other validation labels have GT support.
- Left-calf residual: 221 train images, 5.33M train pixels; only 6,666 validation pixels predicted versus 1.33M GT; IoU 0.1549%.
- Background errors may arise from detection, ROI coverage, or parsing. Confusion alone cannot attribute cause. User authorized a fixed-sample baseline failure inspection to distinguish these; this inspection has NOT been performed.

The full per-class diagnostic JSON is preserved beside this handoff as `docs/train-frequency-baseline-analysis-2026-11-16.json`. Original temporary outputs: `.runtime/train-frequency-baseline-analysis.json`, `.runtime/mask_frequency_readonly.py`. The JSON has class counts, validation GT/predicted/TP pixels, IoUs, and top error destinations. Do not lose it by omitting ignored `.runtime` from transfer; the docs copy is the portable record.

## Demo protocol

Freeze validation example IDs BEFORE examining candidate predictions. Include prostheses, residual limbs, ordinary limbs, and difficult/failure cases. Same examples, preprocessing, rendering/palette, and display settings for frozen 60k and improved candidate. Show original image, GT where available, baseline output, candidate output. Save predictions as a demo fallback. Live inference requirement is not firmly specified; do not promise a live Mac runtime. Exact example IDs/count are not yet chosen.

Friday may honestly present a negative or inconclusive result. User explicitly accepted this. Separate completed measurements from proposed methods and future experiments.

## Existing artifacts and operational cautions

Main run directory: `checkpoints/InclusiveHuman10k_R50_resume39000/`:
- `model_0060000.pth`: frozen study starting weights.
- `model_best.pth`: iteration 58,000 best previous completed OVERALL validation; NOT this study's baseline.
- `validation_0060000.json`, `validation_0060000_grouped.json`, `validation_0060000_grouped.confusion.npy`, validation logs and `log.txt`.

60k training reached its safety ceiling, not proven convergence. User interrupted final validation; standalone full validation later completed without extra updates. One late decline is not proof of overfitting. Grouped results exist only for 60k; do not attribute them to 58k. No need to evaluate 58k for this plan.

Old prepared continuation in `checkpoints/InclusiveHuman10k_R50_continue60000/` and its config was rejected as the next task. Preserve it, but DO NOT launch it as the control without designing the agreed matched schedule.

Read these documents rather than reconstructing past debugging:
- `docs/cuda111-environment.md`: Windows runtime/build/launcher.
- `docs/checkpoint39000-recovery.md`: R50 identification, numerical fixes, Windows paging/worker failures.
- `docs/validation-projection-memory.md`: large-image memory-safe projection.
- `docs/early-stopping.md`: current overall-metric stopping policy, which needs explicit experimental selection changes.
- `docs/continuation-60000.md`: history only, not launch authorization.
- `ih10k_paper_text.txt`: local paper, Table 2 around lines 350–365, grouping around 424–428. User considers result a semi-replication. Evaluator/preprocessing/conversion/split parity with paper is NOT established.
- `MISSION.md`, `NOTES.md`, `lessons/`, `learning-records/`: user learning context. Explain PyTorch/model mechanisms concretely; do not infer implementation expertise from research ambition.

Relevant interfaces:
- `maskrcnn_benchmark/engine/validation.py`: streaming full-set metric/confusion, memory safeguards.
- `tools/validate_checkpoint.py`: explicit checkpoint validation and grouping.
- `tools/evaluate_grouped_miou.py`: older PNG evaluator; assumes semantic COCO categories and does NOT directly match converted one-person-category metadata. Do not blindly use it.
- `maskrcnn_benchmark/modeling/roi_heads/parsing_head/loss.py`, `maskrcnn_benchmark/layers/lovasz_losses.py`: hardened losses.
- `maskrcnn_benchmark/modeling/roi_heads/parsing_head/inference.py`: class-plane projection/mask iterator.
- `utils/data/structures/parsing.py`, dataset `coco.py`: annotation-derived left/right swaps initialized in workers.
- `maskrcnn_benchmark/engine/trainer.py`: finite guards, pre-validation checkpointing, best/stopping state.
- `tests/`: numerical, projection, worker, validation, and stopping regressions. Last historical full suite passed 26 tests before grouped support; grouped support was verified by full real-data evaluation. No new suite run in this conversation.

Windows commands only: use `tools/run_cuda111.ps1`, edit canonical files then `tools/sync_cuda111_source.ps1`; active compiled copy is `.runtime/source-cu111`. Do not carry that absolute-path/junction arrangement to Linux without adapting it.

Large images exceed 8,000 pixels on one dimension. Preserve memory-safe streaming projection. Current configs use zero DataLoader workers due to prior Windows commit exhaustion; Linux tuning must be measured, not assumed.

Old RTX throughput near the end: rolling 0.7308 seconds/update, cumulative about 1.0960; full validation 1,225.98 seconds (~20.4 min). These are NOT RX 9070 XT estimates.

## Transfer checklist and concrete next steps

1. Preserve the current working tree and this handoff. Many essential sources/docs/configs/tests/data/checkpoints are modified or UNTRACKED; a Git clone alone is insufficient. Many changes are staged and unstaged. Do not reset/clean/revert. Last observed historical commit `cc168a2` (`buncha stuff`); no new commit made. Prior Git commit failed due to unset author identity; do not invent an identity.
2. Transfer canonical code (including untracked fixes), configs, tests, docs, paper text, dataset annotations + referenced images/masks for all splits, 60k checkpoint, grouped report/confusion, training logs, and any original initialization weights available. User plans to transfer all checkpoints. Preserve checkpoint originals; verify file sizes/checksums after transport. Repo-native data/catalog paths may contain Windows absolutes and need inspection.
3. On Ubuntu, inspect local instructions/skills and actual OS/kernel/driver/software/hardware before choosing a supported ROCm/PyTorch stack. Create an isolated environment; do not install paid services or overwrite the only original assets.
4. Resolve native-operator portability using the smallest defensible changes. Run meaningful operator forward/backward and existing regression checks. Record migration-only changes separately from intervention changes.
5. Verify checkpoint loading and baseline outputs on a fixed small VALIDATION set with an explicit tolerance. If no frozen Windows prediction artifacts were transferred, explain that saved aggregate confusion cannot prove per-image parity; establish an appropriate reference rather than asserting equality. Measure train/update and validation costs.
6. Inspect fixed baseline failures to separate detection/ROI failures from parsing failures. Choose/freeze demo validation IDs before candidate outputs. Avoid turning diagnosis into test-set tuning.
7. Implement configurable weighting-only CE and a disabled/default path preserving baseline behavior; add meaningful verification for mapping, weights, normalization/ignore handling, and finite gradients as appropriate. Respect applicable skills (e.g. test-boundary discussion if explicitly using TDD); do not reopen settled study decisions unnecessarily.
8. Implement/verify disability-based feasible checkpoint selection, save all group/per-class metrics and feasibility flags, maintain finite guards and pre-validation checkpoints. Keep frozen reference metrics and dataset/evaluator provenance explicit.
9. Specify remaining runtime-dependent parameters (update budget/LR/eval interval/seed/optimizer-state policy) transparently, fit candidate and matched control before Thursday cutoff, and create separate run directories. An optimizer-state reset decision should be identical across candidate/control. Do not overwrite baseline or saved-best weights.
10. Run candidate first, then equal-budget unchanged-objective control. Complete full validation and side-by-side figures. If migration consumes the budget, report the limitation rather than manufacturing improvements.
11. Revise methods, add justified combinations/ablations/seeds, then conduct matched original-initialization training for main paper results. Only evaluate finalized methods on test; describe single-seed pilot findings as preliminary.

## Skills and interview state

User explicitly invoked `/grill-me`, which delegates to `grilling`. The skill was read from the Windows user skill directory. It uses numbered frontier rounds, recommendations accepting “yes,” fact-finding agents, and shared-understanding confirmation before execution. The user has now confirmed shared understanding. Interview questions Q1–Q36 are resolved as reflected above; do not replay them. This handoff request, not more questioning, is the immediate task.

Relevant skills for continuation: diagnosing-bugs for runtime failures; research for a substantive primary-source investigation; codebase-design if interface design warrants it; tdd if test-first work is chosen/requested; code-review when appropriate. No automatic mandate to invoke every skill. Do not spawn agents unless applicable instructions authorize it; grilling explicitly authorized the fact-finding agent used here.
