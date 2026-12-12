# Exploratory continuation of the combined candidate

November 19: the user stopped the control at update 186 and redirected effort
to continuing the trained combined candidate until validation shows diminishing
returns. This supersedes the immediate matched-control training priority.
The original study remains unfinished; this continuation alone cannot show the
benefit of the intervention over equally trained control.

Parent: `checkpoints/fresh_study_seed103/no_cache_combined/model_0060000.pth`.
Continue its weighted CE and CE/Lovasz 1.25/.75 objective, all model weights,
SGD momentum, scheduler state, and paired data/augmentation RNG. Keep the current
LR at 1e-5. There is no restart, new warmup, or automatic LR increase. The source
checkpoint/runner/native binaries/data are verified and preserved. New outputs
go to `checkpoints/fresh_study_seed103/combined_continuation`.

Policy defaults:

- Full validation every 2,000 additional updates, starting at 62k.
- Disability macro mIoU remains primary. Candidate common mIoU must meet the
  parent's exact 0.4185465155640393 score for a checkpoint to be eligible.
- Retain every new eligible disability record, including small improvements.
  Reset patience when cumulative gain above the last meaningful-gain anchor
  exceeds 0.001 absolute mIoU (0.1 percentage point).
- Stop after three consecutive validations without that meaningful eligible
  gain. Infeasible common scores count toward patience. This is a plateau
  heuristic, not proof of convergence or detection of the instant before
  overfitting. Select the best retained validation checkpoint afterward.
- Log all training losses; they remain diagnostic. Falling training loss does
  not justify continuing after validation plateaus or worsens.
- Recovery checkpoints every 500 updates, before/after validation, and on clean
  stop. Validation checkpoints and grouped confusion/reports are retained.
- Safety ceiling 100k total; retain Friday November 20, 8 a.m. EST cutoff for
  the 9 a.m. demo. A cutoff may end training before plateau is established.
- Same dedicated GPU stream, both no-cache flags, MIOpen setting, finite
  guards, layer tracing, and global gradient cap10 as the parent. Runtime
  numerical corruption and host memory growth remain unresolved.

Run/resume from the project root:

```bash
bash tools/run_candidate_continuation.sh
bash tools/run_candidate_continuation.sh --resume
```

The continuation state embeds its authoritative history and stopping state in
`latest.pth`. Resume refuses changed continuation settings or source hashes.
If validation was interrupted, resume reevaluates that checkpoint before the
next update. `history.json` records `best_checkpoint`, which remains the parent
if no continuation checkpoint qualifies. Original matched-study sources and
artifacts are not modified.

## Why the 16-hour estimate differed from Windows

The Linux candidate `updates.jsonl` records about 14.03 hours for 60,385 logged
updates including replays. Adding six reference-cost validations gives roughly
15.8 compute hours, excluding pauses. This was an estimate for a fresh 60k
control, not for an additional short continuation.

The transferred Windows `InclusiveHuman10k_R50_resume39000/log.txt` contains
multiple attempts starting at 39k. Its final cumulative update time is 1.0960
seconds/update, which would correspond to about 6.4 hours for the 21k updates
from 39k to 60k before validation. That workload could fit the user's eight-hour
recollection, but the exact remembered run is not established. There is no
matched cross-platform timing harness here, so a hardware slowdown cause is
not established. No runtime safeguards were disabled to chase throughput.
