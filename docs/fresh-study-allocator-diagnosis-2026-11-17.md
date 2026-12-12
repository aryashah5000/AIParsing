# Update 901: reproducible allocator hazard and startup guard

**User-environment follow-up:** The user supplied their actual terminal values:
all three allocator aliases and `MIOPEN_FIND_ENFORCE` were unset,
`LD_LIBRARY_PATH` was empty, and `LD_PRELOAD` was unset. A fresh process with
all aliases unset confirmed `expandable_segments=False`. Therefore the
inherited expandable-allocator hypothesis **does not explain the original
failures**. The guard below prevents an independently reproduced hazard, not
a demonstrated fix for the reported crashes. See the
[in-process diagnostic follow-up](fresh-study-inprocess-diagnostic-2026-11-17.md).

The user's second combined attempt stopped before update 901, after 900
completed updates. Recovery succeeded: model/optimizer/scheduler/RNG and the
exact transformed failing batch are preserved under
`checkpoints/fresh_study_seed103/combined_retry1`. The image index is 4420,
`LDBodyParsing_006247.jpg`. These real-run files were read, not overwritten.

**A setting-dependent numerical failure is reproduced locally, but the user's
subsequent terminal settings rule it out as the original cause.** The prior
provenance did not record those settings. Enabling expandable segments in a
diagnostic process does not establish that it was enabled originally.

## Evidence

Replaying the recovered update in a fresh tool process produced finite losses
in three forwards and fifty full forward/backward/update repetitions from the
same saved state. Alternating large-allocation NaN poisoning did not provoke
the failure. A bounded continuation from 900 through 1300 also remained finite.

Enabling `expandable_segments:True` before importing PyTorch caused failures
immediately at update 901 in **two independent trials** on this same recovered
state: one rejected gradients, the other rejected multiple losses. Their first
flagged modules differed. Some later CPU-saved tensor values were finite even
when the asynchronous GPU finiteness probe had reported otherwise. This points
to a runtime/allocator interaction; it does not establish a defective `.g`
convolution or a bad training image.

With the new startup guard, inherited `expandable_segments:True` is replaced
before importing PyTorch, and the actual allocator reports
`expandable_segments=False`. The same 400-update continuation completed
finitely. A real-CLI smoke test with all three inherited aliases explicitly
set True also confirmed the runtime setting False and finite disposable updates.

There is a [related upstream gfx1201 report](https://github.com/pytorch/pytorch/issues/195202)
of expandable-segment allocator numerical corruption in a different workload.
It motivated the A/B probe; the local measurements above, not that report
alone, establish the reproduced hazard here.

## Change

`utils/study_allocator.py` normalizes the allocator aliases and disables
expandable segments while preserving other allocator options. The study
runner invokes it **before torch/model imports**. Changes affect only that
Python process, not the parent terminal or global Conda settings.

The runner records inherited values, effective configuration, and actual
runtime allocator settings, and rejects a runtime still using expandable
segments. Comparison/resume signatures compare effective/runtime settings;
inherited aliases remain audit metadata. Both control and candidate receive
the same guard. Loss weighting, CE/Lovasz coefficients, LR, optimizer, and
training budgets are unchanged. No samples are skipped or automatically retried.

Tests: **37 passed, 58 subtests passed**. New pure-environment tests cover
unsafe inherited settings, preserving other options, absent settings, and
alias priority. The actual CLI override and guarded continuation test the
CUDA initialization boundary directly. Diagnostic scripts/logs remain under
`.runtime/nonfinite-901/`; no diagnostic hooks were added to model source.
See [measurement record](fresh-study-allocator-diagnosis-2026-11-17.json).

## Unresolved original failure and study provenance

The user supplied the requested settings; all allocator aliases were unset.
Their subsequent diagnostic continuation completed 900 → 1900 without a
failure. The original cause remains unresolved; the startup guard alone must
not be described as resolving it. See the linked in-process follow-up for
current evidence.

Do not silently resume the old checkpoint across this source/runtime change.
Keep the failed attempts and checkpoint as evidence. A new candidate output
directory such as `combined_retry2` avoids overwriting either attempt. No
replacement long run has been launched by the agent.
