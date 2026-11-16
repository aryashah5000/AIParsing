# Bounded-memory parsing projection

Validation failed after saving iteration 48,000 while requesting a float32
array shaped `(5760, 5849, 62)`. That is 8,355,499,520 bytes, or 7.78 GiB, for
one intermediate score array.

The old projection created a full-image 62-channel semantic-score buffer even
when no semantic fusion input was supplied. It also resized all class channels
of each detected region together and duplicated a foreground mask across all
62 channels. Large images/boxes could therefore require several giant arrays
simultaneously. Returning all projected person masks as a list added further
memory pressure during validation.

## Change

- Resize one padded class-score plane at a time, maintaining the best score
  and label at each location. A full-resolution 62-channel score cube is no
  longer constructed. Strict `>` comparisons retain the original lowest-class
  tie behavior.
- When semantic fusion is supplied, preserve the original foreground gating
  and fusion weight using a second per-class pass. Fusion planes are also
  resized individually.
- Keep `parsing_results` returning a list for existing callers. Add
  `iter_parsing_results` so validation can consume one label mask at a time
  and merge it in place.
- Accumulate validation confusion counts in 256-row blocks, avoiding
  image-sized temporary int64 arrays.

The model, its 256×256 predictions, image resolution, confidence threshold,
and detection ordering are unchanged. The implementation still needs 2-D
image/region-sized arrays; it removes the extra class dimension from the large
work buffers rather than claiming memory usage is independent of image size.

## Verification

A regression test reproduces the old failure at the public projection boundary
using a memory-allocation guard, without actually allocating the giant buffer.
Parity tests compare label masks with the original dense-score algorithm for
clipped boxes, all 62 channels, tied scores and optional semantic fusion.
Another test verifies histogram counts over multiple row blocks, including
ignored pixels.
All 26 automated tests passed, along with Python syntax checks.

The iteration-48,000 checkpoint also passed real validation on
`LDBodyParsing_004018.jpg` (8,640×5,760). That single-image check took about
79 seconds. Peak process working set was about 3.80 GiB; peak process commit
was about 10.30 GiB, including PyTorch, model, DLL mappings and other buffers.
The complete machine's memory use is not represented by those process metrics.
This was a bounded validation check, not a full validation result or a training
resume. Artifacts are in `.runtime/logs/large-image-validation.json`.

After the source sync, resume with the same command:

```powershell
.\tools\run_cuda111.ps1 tools/train_net.py --config-file configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_resume39000.yaml
```

The output folder's `last_checkpoint` currently selects `model_0048000.pth`, so
the run resumes at iteration 48,000. No full training run was launched as part
of this fix.
