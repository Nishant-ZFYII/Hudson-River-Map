# Gaussian Splat Pipeline — Hudson River Esplanade

This branch holds the **code, campaign record and paper** for the 3D Gaussian
Splatting reconstruction of the esplanade. It does not hold the model or the
renders — those are hundreds of gigabytes and live on Hugging Face.

The `main` branch of this repository is the LiDAR point-cloud map and is
unchanged by anything here.

## Layout

| path | what |
|---|---|
| `src/` | 82 Python files — the whole pipeline: training, evaluation, metrics, rendering, export |
| `experiments/` | 14 campaign shell scripts, plus `winner.args` (the shipped configuration, with the evidence for each flag in comments) |
| `record/` | 24 markdown documents. Start with `20_findings.md`; `18_ablations.md` is the 3,391-line chronological log including the wrong turns |
| `paper/` | `paper.md` (prose) and `ieee/main.tex` (IEEEtran two-column) |
| `viewer/index.html` | the browser walkthrough — streams sections from the Hugging Face dataset |

## Published artifacts

| | |
|---|---|
| Walkthrough (WASD) | https://huggingface.co/spaces/NishantPushparaju/hudson-esplanade |
| Figure gallery | https://huggingface.co/spaces/NishantPushparaju/hudson-esplanade-figures |
| Splat sections (522 MB) | https://huggingface.co/datasets/NishantPushparaju/hudson-esplanade-splats |
| TensorBoard logs (47 runs) | https://huggingface.co/datasets/NishantPushparaju/hudson-esplanade-tensorboard |

## Headline result

Switching on three mechanisms that were already in the codebase and disabled
gave **+22.15%** in band-2 coherence on held-out views (t = +3.93). Twenty-two
subsequent arms of parameter tuning gave **+0.001** band-1 coherence and
**+0.18 dB**. Auditing for what was switched off was worth roughly twenty times
what tuning what was running was worth.

The final model: 19 chunks over 1,142 m, 56,368,764 gaussians, 67 h 03 m on one
GPU. Held-out evaluation on 285 unseen views — PSNR 18.35, SSIM 0.252,
LPIPS 0.523.

## Reproducing

`src/` expects a venv with gsplat 1.5.3 and PyTorch; it is not vendored.
`experiments/campaign_LIVE.sh` is the orchestrator and is resumable — a run
whose output directory already holds a finished model is skipped.
