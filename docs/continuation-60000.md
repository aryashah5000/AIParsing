# Continue from the validated 60,000 checkpoint

The continuation configuration is
`configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_continue60000.yaml`.
It uses a separate output folder and a copy of the iteration-60,000 checkpoint.
Original checkpoints remain unchanged. The completed standalone validation at
60,000 (21.7373% overall mIoU including background) has been incorporated into
the copied early-stopping state. The previous best checkpoint at 58,000
(22.6349%) is copied into the new folder as `model_best.pth`.

The continuation starts with one unsuccessful evaluation already counted.
Validation remains every 2,000 iterations. A gain greater than 0.001 mIoU
(0.1 percentage point) resets patience; five unsuccessful evaluations stop
training. If no meaningful gain occurs, the existing rule can stop around
68,000. Every new record is saved even when its gain is smaller than that
threshold. The learning-rate schedule and optimizer are restored unchanged.

The maximum is raised to 100,000 as a safety ceiling, not a required duration.
No full training run was launched during preparation. Run from the project root:

```powershell
.\tools\run_cuda111.ps1 tools/train_net.py --config-file configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R50_continue60000.yaml
```

The supplied IH-10K paper reports AIParsing ResNet-50 mIoU of 30.97 overall,
46.34 common, and 17.51 disability-related (Table 2). Those are reference
results; matching split, preprocessing, instance conversion, background policy,
absent-class convention and evaluator have not all been verified. Training
longer alone does not guarantee matching them. This continuation does not stop
automatically at a numerical paper target. Training loss remains diagnostic;
held-out validation mIoU determines diminishing returns for early stopping.
