# Two-model presentation demo

This supersedes the single-candidate demo setup. Same image, validation
preprocessing, score threshold, class palette, overlay strength and display
size are used for both models. They share one dedicated GPU stream and run
sequentially in the same request thread.

| Panel | Checkpoint |
| --- | --- |
| Control | `checkpoints/InclusiveHuman10k_R50_continue60000/model_resume_0060000.pth` |
| Changed | `checkpoints/fresh_study_seed103/combined_continuation/model_0066000.pth` |

The control is the historical Windows 60k model, confirmed to have identical
model tensors to the original evaluated 60k checkpoint. It is not the cancelled
fresh-seed103 control. The changed model is the selected continuation checkpoint,
not the final 72k checkpoint. This historical comparison differs in training
initialization, schedule, runtime and some shared numerical corrections, so it
does not establish a causal gain from weighting/balancing alone. The page
states this limitation.

The browser shows original, control, changed, and GT for prepared validation
examples. Arbitrary uploaded photos have no GT panel. The legend covers classes
predicted by either model. The same frozen eight validation IDs are retained;
no examples were replaced after inspecting model outputs.

## Run on Linux

```bash
cd /home/arya/Projects/AIParsing
bash tools/run_parsing_demo.sh
```

Open `http://127.0.0.1:8765` on Linux. The two checkpoint paths above are now
the defaults. No additional Python packages are needed. Keep this terminal
open. Stop with Ctrl+C. No training is performed.

## Open on the Mac from elsewhere

Tailscale still needs to be installed and authenticated on both computers.
On Linux:

```bash
curl -fsSL https://tailscale.com/install.sh -o /tmp/tailscale-install.sh
sh /tmp/tailscale-install.sh
sudo tailscale up
```

Install the Mac client from https://tailscale.com/download/mac and sign in to
the same account. Then in a second Linux terminal, with the demo running:

```bash
sudo tailscale serve --bg http://127.0.0.1:8765
tailscale serve status
```

Open the HTTPS URL it prints on the Mac. Follow an HTTPS enablement prompt if
shown. Serve is private to your Tailscale network; do not use Funnel. Keep the
Linux computer powered, awake and online. Test the Mac using a phone hotspot
before the presentation. Remote connectivity and Safari rendering require a
real Mac device test; this session has no browser automation tool.

Official instructions: https://tailscale.com/docs/install/linux and
https://tailscale.com/docs/features/tailscale-serve.

## Offline fallback

Copy `.runtime/demo/AIParsing-comparison-offline.html` to the Mac. It is a
standalone page with all eight examples, both models' overlays and GT. Open
it directly in Safari. The page explicitly identifies saved/precomputed
predictions, disables uploads, and needs no network. The old single-model
fallback remains separate and unchanged.

Regenerate the comparison fallback if models or rendering change:

```bash
bash tools/run_parsing_demo.sh --export .runtime/demo/AIParsing-comparison-offline.html
```

## Verification

Both checkpoints loaded with strict state matching and completed GPU inference
on the eight frozen examples. Generated fallback model IDs, all image panels,
precomputed labeling and embedded JavaScript syntax were checked. Live HTTP
prepared/upload identity checks are saved in
`.runtime/demo/comparison-http-verification.json`. They verify that the control
and changed models give distinct overlays for ID23 and that submitting the
same image via either input path gives identical results for each model.

Runtime instability remains unresolved; successful demo checks do not establish
long-run ROCm stability. Keep the offline fallback available.
