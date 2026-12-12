# Transferred artifact investigation — November 17, 2026

The repository was searched again, including ignored files, checkpoint
directories, historical Python caches, environment records, and runtime
folders. This expanded the available evidence but **did not establish the
cause of the Windows/Linux metric difference**. No model, dataset source,
working ROCm package, study floor, or diagnostic tolerance was changed.

## Useful recovered records

- `checkpoints/original-environment-packages.json` records the original
  Windows environment, including NumPy 1.21.6, Pillow 8.2.0, and OpenCV
  4.5.2.54. It predates the isolated CUDA111 PyTorch replacement; its older
  Torch entry must not be mistaken for the final validation environment.
  `docs/cuda111-environment.md` describes that replacement and the retained
  Pillow version. Its exact isolated inventory under `.runtime/logs` was
  not found in this transfer.
- Windows CPython 3.7 bytecode caches contain historical code objects.
  Transform, FCOS-inference, pooler, and ROIAlign executable code matches
  current source when compiled with Python 3.7 (ignoring filenames and line
  tables). Cached validation, parsing projection, and detector modules differ.
  Some caches date to November 7 and the validation cache to November 15.
  These reference the canonical Windows tree, not the isolated
  `.runtime/source-cu111` tree, and do not identify the exact code used by
  final Windows validation. No attempt was made to execute these stale
  caches as the reference model.
- The frozen 60k and prepared continuation alias have identical model keys
  and identical values in every model state tensor; both record iteration
  60,000. The alias is not an independent inference reference.

No final-run Windows per-image predictions, intermediate activations, or
transferred active `.runtime/source-cu111` copy were found. The PNG predictions
under `.runtime/parity-diagnosis` are the new Linux diagnostic captures.

## Test the dependency difference instead of assuming it is harmless

The current ROCm environment uses NumPy 2.4.6, Pillow 13.0.0, and OpenCV 5.0.0.
An isolated CPU environment was created at `.runtime/envs/parity-legacy-cpu`
with Python 3.7.12 and the recorded old image-processing package versions.
It does not replace or alter `aiparsing-rocm`.

The ordinary Linux Pillow 8.2 wheel initially decoded the four fixed JPEGs
differently from current Pillow, but this was **not a valid reproduction of
Windows**: that wheel bundles plain libjpeg 9. Inspection of the matching
Windows `Pillow-8.2.0-cp37-cp37m-win_amd64.whl` showed bundled
**libjpeg-turbo 2.0.6**, with JPEG8 ABI.

To remove that confound, official libjpeg-turbo 2.0.6 sources were built with
`WITH_JPEG8=1`, and Pillow 8.2.0 was built against that library in the isolated
environment. Runtime inspection confirms JPEG 8.0 and libjpeg-turbo 2.0.6.
This matches the recorded Windows package/library versions, not a recovered
Windows output artifact, and does not prove identical platform builds.

For validation IDs **8, 23, 46, 49**, current Pillow and the Windows-matched
legacy build now produce **identical decoded RGB arrays and resized RGB
arrays**. The original mismatch was caused by the nonmatching Linux wheel's
JPEG library. It must not be cited as the explanation for the study discrepancy.

Frozen-model outputs for those four IDs were then captured once on AMD and
projected by both the old NumPy/OpenCV stack and the current stack, using the
actual current pure-array projection functions. All four final label masks,
score orders, and selected detection indices are identical. This isolates
CPU postprocessing from model computation for the sample. On synthetic float
planes, OpenCV versions do differ at a few entries by up to about `1.19e-7`,
without changing the tested argmax labels. Neither result establishes parity
on every possible score plane or validation image.

## Artifacts and conclusion

Portable [measurement summary](parity-artifact-search-2026-11-17.json).
Diagnostic scripts, source downloads, decoder builds, per-image arrays,
captured ROI probabilities, and projected PNG comparisons are under
`.runtime/parity-image-processing/`. CPU environment setup/build logs use
the `.runtime/parity-*` prefix. These are machine-local diagnostic artifacts.

This search supports the user's statement that the same dataset/source files
were transported, while showing that the complete original execution stack
was not transported as a runnable reference. The extra sample checks do not
expose a preprocessing or projection bug. They leave the cross-platform
computation difference unlocalized; claiming a decoder fix or adjusting the
acceptance threshold would go beyond the evidence.
