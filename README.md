# Gaussian Splat Pipeline — Hudson River Esplanade

This branch holds the **code, project record and paper** for the 3D Gaussian
Splatting reconstruction of 1,142 m of the Hudson River Park esplanade. It holds
no model data or renders — those are gigabytes and live on Hugging Face. The `main`
branch of this repository is the true-colour point-cloud map and is unaffected by
anything here.

## What is published

| | link |
|---|---|
| **Splat walkthrough** (browser, full resolution and colour) | https://huggingface.co/spaces/NishantPushparaju/hudson-esplanade |
| **Point-cloud map** | https://nishant-zfyii.github.io/Hudson-River-Map/ |
| Model sections, 56.4 M gaussians, 1.75 GB | https://huggingface.co/datasets/NishantPushparaju/hudson-esplanade-splats |
| Point cloud, 72.7 M points | https://huggingface.co/datasets/NishantPushparaju/hudson-esplanade-pointcloud |
| Training logs, 47 runs (TensorBoard) | https://huggingface.co/datasets/NishantPushparaju/hudson-esplanade-tensorboard |
| Figure gallery, 2,422 captioned figures | https://huggingface.co/spaces/NishantPushparaju/hudson-esplanade-figures |
| Raw survey data, 520 GiB of `.mcap` | `gs://asas-poc-data/HRP/Hudson Piers Data Collection/08152026/` |

## Layout

| path | what |
|---|---|
| `src/` | The pipeline: training (`splat_train.py`), evaluation, metrics, rendering (`splat_fly.py`), point-cloud building (`build_clean_map.py`), web export (`export_spz_web.py`, `export_local_web.sh`), TensorBoard conversion (`jsonl_to_tb.py`), figure gallery (`make_gallery.py`) |
| `experiments/` | Campaign scripts and `winner.args`, the shipped training configuration with the evidence for each flag |
| `record/` | The project record. Start with `20_findings.md`. `21_r5_results.md` covers the final run and the browser work; `18_ablations.md` is the full chronological log, wrong turns included |
| `paper/` | `paper.md` (prose) and `ieee/main.tex` (IEEEtran two-column; compiles unmodified on Overleaf) |
| `viewers/splat/` | The splat walkthrough (Spark, three.js) |
| `viewers/pointcloud/` | The point-cloud map (Potree 2.0) |
| `tools/ksplat_tool/` | Node scripts that drive Spark's own encoder: `.splat`→`.ksplat` and `.ply`→`.spz` |
| `tools/viewer_test/` | Headless-Chrome test harness used to verify the viewers: every section, full drives, pose captures, sharpness comparisons |

## Rebuilding the web data

```
cd src
python export_spz_web.py $(seq 0 18)     # npz -> .spz, full SH degree 3, local origins
```

This needs Node 20 or newer and `npm install` inside `tools/ksplat_tool`. Two details
are load-bearing:

- **Local coordinates.** Each section is written relative to its own origin, and the
  viewer restores the offset with `mesh.position`. The scene sits about 1,040 m from the
  world origin, and Spark stores splat centres as float16, which at that range snaps
  every gaussian onto 1 m planes.
- **Spherical harmonics at 6 bits.** Spark's `.spz` encoder stores SH at 4–5 bits, which
  rounds most of this model's view-dependent colour to zero. That costs 18% of
  sharpness, measured against the offline renderer. The exporter rewrites the SH block
  at 6 bits.

## Results

- Auditing for mechanisms present but switched off gave **+22.15%** band-2 coherence on
  held-out views (t = +3.93). Twenty-two arms of parameter tuning afterwards gave
  **+0.001**.
- Final model: 19 sections, 56,368,764 gaussians, 67 h on one GPU. Held-out (285
  unseen views): PSNR 18.35, SSIM 0.252, LPIPS 0.523.
- In the browser: **92.5%** of the offline renderer's sharpness at the same viewpoint,
  50–62 FPS on an RTX 5090.

## Reproducing training

`src/` expects a Python venv with gsplat 1.5.3 and PyTorch; neither is vendored.
`experiments/campaign_LIVE.sh` orchestrates the campaign and is resumable: a run whose
output directory already holds a finished model is skipped.
