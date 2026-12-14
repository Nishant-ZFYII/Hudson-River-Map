# 17. Instrumentation specification and figure catalogue

Master spec for measuring, recording and plotting the Hudson esplanade 3D Gaussian
Splatting work. Consolidates ten dimension surveys and their completeness critiques
into one implementable document. Written 2026-12-09, before R5 launches.

Companion records: `16_gaussian_splat.md` (what the pipeline is), `18_ablations.md`
(what we measured and why the power ratio nearly fooled us).

---

## 1. Purpose and scope

We have one 1.14 km corridor map, six training runs to document, a 23 h run about to
launch and a 50 h run behind it. The deliverable is a paper-grade write-up: ~87
figures, every number traceable to a file on disk, every long run restartable without
losing a record.

This document fixes three things so they stop being decided ad hoc:

1. **What is written to disk, by whom, in what format.** Append-only JSONL plus a
   per-run manifest. One schema, used by every run, so `splat_figs.py` never has to
   guess.
2. **What must be recorded inside the training loop** because it cannot be recovered
   from a saved `.npz` afterwards. This list, and only this list, is a reason to delay
   the launch.
3. **What can be computed later** from the exported models plus the photographs. This
   is how R1-R4 get figures without 12 h of retraining.

Scope boundaries, stated once:

- **Six runs.** R1 baseline full map (19 chunks, 5k); R2 capacity ablation (chunk 2,
  `seed_voxel 0.014`); R3 iterations ablation (chunk 2, 15k); R4 artifact-fix ablation
  (chunk 2, needle clamp + opacity reset); R5 full map 15k + fixes (~23 h); R6 merged
  run1+run2 in two variants, R6a controlled at 1.0 m spacing and R6b max-quality at
  0.5 m (~30 h + ~50 h).
- **Three of them are already trained with no in-loop instrumentation.** R1, R2, R3
  have only 500-iteration stdout blocks. As of writing, the two candidate chunk-2 runs
  that will become R4 (`splat_c1`, `splat_c2`, both 15k, clamp on, reset off/on) were
  launched **without `--metrics_dir`**, so they too will produce no `train.jsonl`. They
  also share the GPU with each other, so their power, energy and step-time numbers are
  unusable for cost comparison. Both facts must be disclosed, not papered over.
- **Device-wide counters.** GPU power and utilisation cannot be attributed per process.
  Any run whose cost is to be reported must own the GPU alone. `experiments/common.sh`
  already enforces this with `guard_exclusive`; `SHARED=1` is the documented escape and
  it must stamp the manifest.
- **Out of scope here:** the registration of run1 into run2's frame (record 16), and
  the content of the paper itself. This is the measurement plan.

Two inherited constraints shape everything below.

- **PSNR is not the primary metric.** Across the three chunk-2 ablations PSNR moved
  0.069 dB while band sharpness moved 57% relative. PSNR stays in the tables for
  comparability with the 24-27 dB literature, nothing more.
- **The raw power ratio is not the primary metric either.** It rewards the defect: the
  15k model raised hi-freq power 0.168 -> 0.264 while growing its >50:1-anisotropy
  needle population 2.76% -> 20.21%. The primary sharpness metric is the
  **coherent band ratio** `rho^2 * var(render_band)/var(photo_band)`, already
  implemented in `splat_eval.py`, reported always beside its incoherent complement.

---

## 2. On-disk schema

### 2.1 Layout

One directory per run under `/home/asas_labs/hudson/runs/<RUN>/`. `<RUN>` is the run id
stamped into every record: `R1_baseline`, `R2_capacity`, `R3_iterations`, `R4_artifact`,
`R5_full15k`, `R6a_merged_1m`, `R6b_merged_0p5m`.

```
runs/<RUN>/
  manifest_<session>.json     one per process start (provenance, never overwritten)
  train.jsonl                 APPEND-ONLY, written from inside splat_train.py
  arrays_<session>.npz        histogram / percentile-vector sidecar (see 2.5)
  gpu.jsonl                   APPEND-ONLY, written by gpu_telemetry.py (1 Hz)
  host.jsonl                  APPEND-ONLY, host RSS / CPU / disk (1 Hz, same daemon)
  views.jsonl                 APPEND-ONLY, one line per evaluated view (splat_eval.py)
  summary.json                aggregate of views.jsonl, rewritten atomically
  eval_manifest_<stamp>.json  evaluator provenance, one per eval pass
  masks/<view>.png            this model's alpha coverage mask (for common-mask eval)
  preds/<view>.png            uint8 render of every test/probe view
  probe/<chunk>/<iter>/*.png  probe-view renders at each probe checkpoint
  ckpt/slot{0,1}.pt           rotating mid-chunk checkpoints (atomic rename)
  snap/chunk<ci>_it<iter>.npz log-spaced model snapshots, ONE chunk only
  train.log                   raw stdout tee (human monitoring + legacy recovery)
  figs/                       splat_figs.py output, .png + .pdf per figure
```

Nothing in this tree is ever rewritten in place except `summary.json`, which is written
to `summary.json.tmp` and `os.replace()`d.

### 2.2 Crash-safety rules (all streams)

1. **Append-only line-delimited JSON.** `open(path, 'a', buffering=1)`. One record per
   line, written with a single `f.write(json.dumps(rec) + '\n')`.
2. **fsync at a bounded interval**, not per record: every `flush_every` records
   (default 50) and unconditionally at every `phase_end`, `chunk_end`, `opacity_reset`
   and `checkpoint` record. Per-record fsync would perturb the step time we are
   measuring.
3. **A truncated final line is the only possible damage.** Every reader must discard a
   trailing line that fails to parse. `splat_figs.jl()` already does this; keep it.
4. **Every record carries `seq`** (monotonic within a session) and `session`. A gap in
   `seq` is a lost record; a reset to 0 is a new process.
5. **Binary artefacts are written temp-then-rename.** `np.savez(path + '.tmp')` then
   `os.replace(path + '.tmp', path)`. Never a partially written `.npz` that the resume
   logic would mistake for a finished chunk.
6. **Two rotating checkpoint slots.** Write slot `(n % 2)`, fsync, then update
   `ckpt/latest` (a one-line pointer file) by atomic rename. An interrupted write can
   therefore never destroy the only copy.

### 2.3 Resume without double counting or gaps

`splat_train.py` skips any chunk whose `chunk_%03d.npz` exists, so resumption is
chunk-granular today. With mid-chunk checkpointing (section 4.9) it becomes
iteration-granular. Either way the metric stream needs an explicit dedupe rule:

> **Dedupe rule.** For each `(chunk, kind)`, keep only records from the **last session
> that produced a `chunk_end` record for that chunk**. Records from an earlier session
> that was killed mid-chunk are discarded, not concatenated.

Without this, a chunk trained 90% in session A and retrained in session B plots as two
overlapping growth curves and a gaussian count that jumps backwards. The rule is
implementable in six lines and must live in the reader, not in the writer.

A `resume` record is written at every process start:

```json
{"kind":"resume","seq":0,"run":"R5_full15k","session":"1765300000_412233","t":1765300000.1,
 "t_mono":812.44,"reason":"manual_restart","resumed_chunks":[0,1,2,3],
 "first_chunk":4,"argv":["splat_train.py","--out","splat_R5", "..."],
 "script_sha":"9f2c1a...","prev_session":"1765211111_380012"}
```

`iter_global` is defined so the x-axis survives restarts:
`iter_global = chunk_base[ci] + it`, with `chunk_base` persisted in the manifest.
Chunk boundaries are **not** restarts inside one optimisation — each chunk is an
independent model — so the global axis is used only for systems quantities (wall clock,
power, memory) where device state genuinely is continuous. Optimisation curves are
plotted per chunk with chunk as the series.

### 2.4 `train.jsonl` record kinds and fields

Common envelope on every record: `kind`, `seq`, `run`, `session`, `t` (wall),
`t_mono` (monotonic — **add this, it is missing today**).

| kind | cadence | fields |
|---|---|---|
| `run_start` | once per process | `manifest` (path), `gpu_name`, `driver`, `gsplat`, `torch`, `chunk_base` |
| `resume` | once per process | as above |
| `phase_start` / `phase_end` | per phase | `phase`, `chunk`, `dur` (end only), plus phase-specific counts. Phases: `meta_load`, `cloud_load`, `project_cloud`, `chunk_views`, `support_mask`, `seed_pca`, `dog_carve`, `optimizer_build`, `train_<ci>`, `probe_<ci>_<it>`, `export_npz`, `pose_export`, `checkpoint` |
| `chunk_start` | per chunk | `chunk`, `c0`, `c1`, `n_views`, `n_core_views`, `n_seeds`, `n_seeds_pre_cap`, `n_seed_capped`, `n_dog_carved`, `support`, `iters`, `scene_scale`, `grow_scale3d_m`, `prune_scale3d_m`, `epochs_per_chunk`, `grad_steps_per_view`, `raw_hit_frac`, `dilated_frac`, `sky_frac`, `silhouette_frac` |
| `iter` | every iteration, flushed every `metrics_every` (10) | `it`, `chunk`, `view`, `wall`, `l1`, `dssim`, `depth`, `total`, `app_reg`, `n_gs`, `mask_px`, `null_iter`, `depth_sup_frac`, `depth_p50`, `depth_p90`, `depth_p99`, `alpha_in_mask`, `alpha_sky`, `alpha_silhouette`, `oob_frac`, `train_psnr`, `step_ms`, `sh_active`, `nnz`, `tiles`, `radius_p50_px`, `frac_subpixel` |
| `kernel` | 1 iteration in 100 | `it`, `chunk`, `kernel_ms`, `step_ms` |
| `phase_ms` | 1 iteration in 50 | `it`, `chunk`, `ms_upload`, `ms_forward`, `ms_loss`, `ms_backward`, `ms_optim`, `ms_strategy` |
| `refine_grow` | every refine (100 it) | `it`, `chunk`, `n_dupli`, `n_split`, `n_before`, `n_after`, `n_selected`, `frac_above_grow_grad2d`, `frac_above_split_boundary`, `split_path_live` |
| `refine_prune` | every refine | `it`, `chunk`, `n_prune`, `n_prune_opa`, `n_prune_scale3d`, `n_prune_scale2d`, `n_before`, `n_after` |
| `refine_state` | every refine, **before** `grad2d.zero_()` | `it`, `chunk`, `grad2d_pct` (8), `grad2d_hist_ref`, `vis_count_hist_ref`, `frac_never_visible` |
| `dist` | every `dist_every` (250) | `it`, `chunk`, `n_gs`, `opacity_pct`, `opacity_logit_pct`, `scale_min_pct`, `scale_mid_pct`, `scale_max_pct`, `aniso_pct`, `quat_norm_pct`, `frac_needle_50`, `frac_needle_100`, `frac_faint_0p1`, `frac_faint_0p3`, `frac_solid_0p7`, `frac_at_clamp`, `n_clamp_hits`, `clamp_momentum`, `mean_opacity`, `*_hist_ref` |
| `grad` | every `grad_every` (100) | `it`, `chunk`, `gnorm_means`, `gnorm_scales`, `gnorm_quats`, `gnorm_opacities`, `gnorm_sh0`, `gnorm_shN`, `gnorm_prot`, `gnorm_ptr`, `gnorm_again`, `gnorm_abias`, `frac_nonzero_grad` |
| `grad_terms` | every 500 | `it`, `chunk`, `gn_l1_means`, `gn_dssim_means`, `gn_depth_means`, `cos_photo_depth_means`, `cos_photo_depth_scales` |
| `grad_fullbatch` | 25/50/75/100% of chunk | `it`, `chunk`, `gnorm_*` over all views, `noise_scale_simple` |
| `adam` | every 500 | `it`, `chunk`, `sqrtv_p50_*`, `sqrtv_p90_*`, `upd_to_wt_*` |
| `probe` | every `probe_every` (500) | `it`, `chunk`, `n_probe`, `psnr`, `ssim`, `grad_energy_ratio`, `b1_coh`, `b2_coh`, `b1_pow`, `eval_start_ns`, `eval_end_ns`, `png_dir` |
| `probe_holdout` | every `probe_every` | same fields, on the 8 held-out probe views |
| `seed_render` | once, before iteration 1 | `chunk`, `psnr_train`, `psnr_test`, `psnr_interleaved`, `ssim_train`, `ssim_test`, `b1_coh_train`, `b1_coh_test` |
| `opacity_reset` | per event | `it`, `chunk`, `n_gs`, `value`, `opacity_pct_pre`, `opacity_pct_post`, `frac_clipped` |
| `mem` | every `dist_every` | `it`, `chunk`, `alloc_mib`, `reserved_mib`, `max_alloc_mib`, `max_reserved_mib`, `frag_mib`, `optstate_mib`, `bytes_per_gaussian` |
| `host` | every `dist_every` | `it`, `chunk`, `rss_gb`, `cpu_pct`, `disk_free_gb`, `metrics_mib`, `metrics_lines` |
| `checkpoint` | every `ckpt_every` (2500) + chunk end | `it`, `chunk`, `path`, `slot`, `bytes`, `write_ms`, `sha256_16` |
| `numeric_health` | every 100 | `it`, `chunk`, `nonfinite_loss`, `nonfinite_grad`, `nonfinite_param`, `first_fail` |
| `instr_fail` | on first failure per call site | `site`, `it`, `chunk`, `count`, `traceback` (truncated 400 chars) |
| `chunk_end` | per chunk | `chunk`, `n_total`, `n_in_core`, `n_in_core_and_opaque` (= `n_exported`), `export_frac_core`, `export_frac_opacity`, `frac_below_export_opa_at_end`, `n_resets`, `dur`, `export_delta_psnr`, `export_delta_ssim`, `export_delta_b1coh` |
| `run_end` | once | `total_gaussians`, `dur`, `n_chunks_done`, `n_chunks_skipped` |

Fields ending `_ref` are **not** inline arrays; they are `(session, seq)` keys into the
array sidecar (2.5).

### 2.5 Array sidecar

At `metrics_every=10` the logger still emits one JSON line per iteration. 15,000 iters
x 19 chunks is 285,000 lines before any new field. Adding 128-bin gradient histograms
and 80-bin opacity histograms as JSON float lists multiplies that by an order of
magnitude, and a metrics volume that fills at hour 20 is a crash-safety failure caused
by the crash-safety instrumentation.

So: **scalars and events go to `train.jsonl`; every array goes to
`arrays_<session>.npz`**, keyed `f'{kind}_{seq}'`, written by an appending
`numpy.savez` wrapper that flushes to a temp file and renames at every `dist_every`
boundary. The JSONL record carries only `*_hist_ref = seq`.

Every fixed-range histogram stores **explicit underflow and overflow counts** beside
its bins (`<name>_under`, `<name>_over`). The current `splat_metrics.distributions()`
clamps anisotropy into `[1, 1e4]` and scale into `[1e-4, 1]` with no overflow record,
which piles the tail into the edge bin — and the tail is exactly where the needles and
the dead gaussians live. A heatmap built on clamped bins shows a bright edge row that
readers will read as a mode.

### 2.6 Per-run manifest

`manifest_<session>.json`, one per process start, never overwritten.
`splat_metrics.MetricLogger.manifest()` already writes most of this. Add the marked
fields.

| group | fields |
|---|---|
| identity | `run`, `session`, `prev_session`, `argv`, `args` (full argparse namespace), `cwd`, `host`, `pid`, `t_start`, `t_mono_start`, **`t_wall_minus_mono`** |
| code | `python`, `torch`, `cuda`, `numpy`, `cv2`, `gsplat`, `scipy`, `lpips`, `skimage`, `git_describe`, `script_sha` for **each** of `splat_train.py`, `splat_metrics.py`, `splat_seed.py`, `splat_eval.py`, `splat_fly.py`, `gpu_telemetry.py` |
| device | `gpu_name`, `gpu_uuid`, `driver`, `vbios_version`, `power.limit`, `enforced.power.limit`, `power.default_limit`, `power.max_limit`, `persistence_mode`, `compute_mode`, `ecc.mode.current`, `clocks.max.sm`, `clocks.max.mem`, `memory.total`, `pcie.link.gen.gpumax`, `pcie.link.width.max` |
| host | `cpu_model`, `nproc`, `mem_total_gb`, `disk_free_gb` on the runs volume |
| numerics | **`tf32_matmul`, `cudnn_tf32`, `cudnn_benchmark`, `cudnn_deterministic`, `PYTORCH_CUDA_ALLOC_CONF`, `CUDA_VISIBLE_DEVICES`, `OMP_NUM_THREADS`, `torch_seed`, `numpy_seed`**, and a literal note that gsplat's backward uses atomic accumulation and is therefore **not** bit-reproducible |
| data | sha256 of `splat2/cameras.json`, the `.pcd`, `dog_spheres.json`, the split file, the probe list, the crop set; `n_views`, `spacing`, `img_lag`, `K`, `w`, `h`, `extrinsic`, **and these recorded separately per capture run for R6** |
| exclusivity | `SHARED` flag, `pgrep` snapshot of other GPU processes at launch, `contended_at_launch` bool |
| pre-registration | `primary_metrics` list (see 8.14), `split_hash`, `band_edges_cycles_per_px`, `eval_resolution` |

`t_wall_minus_mono` is re-logged hourly as a `clock` record so an NTP step shows as a
discontinuity rather than as a throttling story.

---

## 3. Telemetry daemon

`gpu_telemetry.py` exists and is correct in design: a separate process, polling
`nvidia-smi` rather than NVML so it has no dependency on `splatenv`, writing
append-only JSONL with `seq`, integrating nothing. Keep it. Three changes.

### 3.1 Query fields

`nvidia-smi --query-gpu=<fields> --format=csv,noheader,nounits -l 1`, in this order.
The daemon probes each field once at startup and drops any the driver refuses, so one
bad name cannot kill a 23 h run (`probe()` already does this).

```
timestamp
power.draw
power.draw.instant
power.draw.average
power.limit
enforced.power.limit
utilization.gpu
utilization.memory
memory.used
memory.total
memory.reserved
temperature.gpu
temperature.memory
clocks.sm
clocks.mem
clocks.gr
pstate
clocks_event_reasons.sw_power_cap
clocks_event_reasons.hw_thermal_slowdown
clocks_event_reasons.hw_power_brake_slowdown
clocks_event_reasons.sw_thermal_slowdown
fan.speed
ecc.errors.uncorrected.volatile.total
retired_pages.pending
```

`power.draw.instant` and `power.draw.average` are the two differently-biased power
estimators; both are added to the existing `power.draw`. `ecc.*` and `retired_pages`
are the difference between "the loss diverged" and "the hardware faulted" and are
checked first when a long run produces a strange figure.

A second query, already implemented, runs at the same cadence:

```
nvidia-smi --query-compute-apps=pid,used_gpu_memory,process_name
```

Its output goes into `rec['procs']` and yields `n_procs`; `contaminated = n_procs > 1`
is the flag that lets every power, clock and step-time figure exclude windows where
something else was on the GPU. Per-process **memory** is attributable even though power
is not.

### 3.2 Sample rate and records

1 Hz for a 23-50 h run (82,800-180,000 samples, ~40-90 MB of JSONL). Each sample is
two `nvidia-smi` subprocesses, so `dt` jitters by tens of milliseconds — which is why
integration must use the recorded timestamps and not an assumed period.

Record kinds: `telemetry_start` (fields, hz, pid), `gpu` (one per sample), `error`
(transient, never fatal), `telemetry_stop` (sample count). Every `gpu` record carries
`seq`, `t` (wall, from `time.time()`), **`t_mono`** and the driver's own `timestamp`
string. Add a `host` stream from the same process: `rss_gb` of the trainer pid,
`cpu_pct`, `disk_free_gb` on the runs volume, `loadavg`.

### 3.3 Energy: trapezoidal integration over irregular timestamps

Energy is integrated in analysis, never in the daemon, so a restart gap can be excluded
rather than silently bridged.

Parse the driver `timestamp` column to epoch seconds `t_i` (**never** the poller's own
clock; they differ by the subprocess spawn latency). Then, over samples sorted by `t`:

```
dt_i   = t_{i+1} - t_i
med    = median(dt)
valid  = dt_i <= 3 * med        and  seq_{i+1} == seq_i + 1
E_J    = sum_{valid}  0.5 * (P_i + P_{i+1}) * dt_i
E_Wh   = E_J / 3600
```

Intervals failing `valid` are accumulated into `energy_gap_wh` and reported separately,
never folded into the total. A `seq` discontinuity is a daemon restart and is an
integration break by definition.

Report four numbers for every window, as a bracket:

| quantity | formula | role |
|---|---|---|
| `energy_wh_trapz_instant` | trapezoid on `power.draw.instant` | primary |
| `energy_wh_trapz_average` | trapezoid on `power.draw.average`, decimated to 1 distinct value per second | cross-check; the field is a ~1 s boxcar, so consecutive sub-second samples are not independent |
| `energy_wh_rect_left` | `sum P_i * dt_i` | assumption-free lower/upper bound |
| `energy_wh_rect_right` | `sum P_{i+1} * dt_i` | the other bound |

If left, right and trapezoid agree within 1% the sample rate was adequate. If instant
and average integrals differ by more than ~5%, the run had structure shorter than 1 s
and the average-field number must not be quoted alone. Publish with every kJ figure:
`n_samples`, `n_gaps`, `gap_seconds_total`, `max_dt`, `trapz_minus_rect_pct`.

`nvidia-smi` exposes **no** monotonic energy counter. NVML's
`nvmlDeviceGetTotalEnergyConsumption` does, and on a GeForce part its support is
undocumented. If `nvidia-ml-py` is installed before R5 launches, probe it **once** at
startup and record either the value or `NVML_ERROR_NOT_SUPPORTED` in the manifest. If
it works it becomes the primary energy number and the trapezoids become the
cross-check. If it does not, the manifest says why the paper has no counter-based
energy. Do not discover this after the run.

Energy is attributed to phases by clipping the power series to each phase's
`[t_begin, t_end]` from `train.jsonl` and integrating inside it. **Refuse to report any
phase shorter than 5 s** (five times the averaging window) without the bracket.

### 3.4 Detecting power and thermal throttling

Throttling is a **measurement**, not an inference from "clock fell while utilisation
stayed flat". Per window:

```
throttle_sw_power_frac    = mean(clocks_event_reasons.sw_power_cap == 'Active')
throttle_hw_thermal_frac  = mean(clocks_event_reasons.hw_thermal_slowdown == 'Active')
throttle_hw_brake_frac    = mean(clocks_event_reasons.hw_power_brake_slowdown == 'Active')
throttle_sw_thermal_frac  = mean(clocks_event_reasons.sw_thermal_slowdown == 'Active')
clock_deficit_frac        = 1 - mean(clocks.sm) / clocks.max.sm
power_headroom_w          = enforced.power.limit - mean(power.draw)
```

A run is declared power-throttled when `throttle_sw_power_frac > 0.05` and
`power_headroom_w < 15`; thermally throttled when either thermal flag is active at all.
These four fractions are already collected by the existing daemon and used nowhere;
they are the proof the step-time attribution figure needs.

The 575 W cap is the headline context: a sustained 110 W draw at
`utilization.gpu = 100%` is the classic signature of a launch-bound workload (many tiny
kernels), not of a power-limited one — which is why `gpu_kernel_ms_per_iter` and
`host_stall_frac` (section 4.7) exist, and why "buy more watts" is probably the wrong
conclusion.

---

## 4. Training-loop instrumentation (unrecoverable)

**63 quantities.** Everything here is destroyed the moment the process exits, because it
is either a trajectory through training or a state the exporter discards. This list,
and only this list, is a reason to delay the R5 launch. Anything not in this list is in
section 5 and can wait.

Three facts make the boundary sharp, and the first two are the reason several
"post-hoc-OK" claims circulating in the surveys are wrong:

- **The exported model is not the trained model.** `splat_train.py` exports only the
  chunk **core** (`c0 <= s_g < c1`, ~0.595 of the population on chunk 2), only gaussians
  with `sigmoid(opacity) > export_opa` (0.02, raised to 0.05 for R4/R5), and casts
  `scales/quats/opacities/sh0/shN` to **float16**. Any distribution read from a
  `chunk_*.npz` is an *exported subset* — biased low on faint needles by construction —
  and must be labelled as such.
- **The appearance affine is learned and thrown away.** `a_gain`/`a_bias` (3+3 per view)
  are optimised and never saved; `pose_*.npz` stores only `views`, `rot`, `tr`. Without
  them **no post-hoc render can reproduce a training-time image**, so every post-hoc
  metric on R1-R4 carries an unknown per-view affine. Saving 6 floats per view is the
  single highest-value one-line change before R5.
- **`quats` are stored unnormalised and exported normalised.** `F.normalize` runs at
  export, so the `.npz` always shows unit quaternions no matter what the trained
  parameters were doing. Quaternion norm is therefore *strictly* unrecoverable, and it
  is a live NaN mode: 15,000 steps at `lr=1e-3` with no weight decay and no
  re-normalisation, and `F.normalize` of a zero vector is NaN.

Overhead column is per-iteration cost at the stated cadence, measured against a
~290 ms step. Target total: **< 1.5%**, verified by the A/B in section 9.

### 4.1 Identity and axis (4)

| # | quantity | cadence | how | overhead |
|---|---|---|---|---|
| L01 | `iter_global` | per iter | `chunk_base[ci] + it`, `chunk_base` in manifest | 0 |
| L02 | `session`, `seq`, `t_mono` | per record | `time.monotonic()` added to the envelope | 0 |
| L03 | chunk manifest: `scene_scale`, `grow_scale3d_m = 0.01*ss`, `prune_scale3d_m = 0.1*ss`, `n_seeds_pre_cap`, `n_seed_capped`, `epochs_per_chunk = iters/len(sel)`, `grad_steps_per_view`, `sh_active_frac`, `pose_frozen_frac`, `n_refine_events`, `n_resets_planned` | per chunk | arithmetic on existing values | 0 |
| L04 | `split_role` per view: `train` / `test` (every 8th) / `block_test` (2/5/10 m gaps) / `probe` (24) / `probe_holdout` (8) | **fixed before launch**, hashed into manifest | a JSON next to `cameras.json`; `sel` excludes `test`+`block_test` | 0 |

L04 is free and cannot be created retroactively. Without it every number this project
has is **training-set reconstruction fidelity**, not novel-view synthesis, and the
"5 dB behind 24-27 dB published" framing compares unlike quantities. Note the
every-8th split at 0.5 m spacing leaves the nearest training view **0.5 m** away with
~90% pixel overlap — near-vacuous interpolation — which is why the contiguous block
gaps are in the split file too.

### 4.2 Loss, photometry and masks (15)

| # | quantity | cadence | how | overhead |
|---|---|---|---|---|
| L05 | `total` | per iter | `loss.detach()` into a preallocated GPU ring buffer; transferred once per flush | ~0.1% |
| L06 | `l1` (unweighted) | per iter | existing `l1.detach()`; log weight `1-ssim_w` separately | 0 |
| L07 | `dssim` | per iter | existing `lss.detach()` | 0 |
| L08 | `depth` (metres) | per iter | existing `ld.detach()` | 0 |
| L09 | `app_reg` | per iter | `a.app_reg*(a_gain[i].pow(2).sum()+a_bias[i].pow(2).sum())` | 0 |
| L10 | `view` | per iter | `int(sel[i])`, plus `s_cam` of that view | 0 |
| L11 | `mask_px` | per iter | `m3.sum()/3` | 0 |
| L12 | `null_iter` | per iter | `mask_px == 0`. Real: `L1 0.0000 D 0.000` at it 1000/4000 (5k) and 10500/13500 (15k) | 0 |
| L13 | `depth_sup_frac` | per iter | `dm.sum()/mask_px` | 0 |
| L14 | `depth_p50/p90/p99` | every 10 | `quantile(|dpt-dp|[dm])`. **Required**: `RGB+ED` is alpha-normalised expected depth, so low-alpha pixels give unbounded residuals and the *mean* swings 0.143-0.371 m between adjacent logged iterations. The median is the honest number | ~0.1% |
| L15 | `train_psnr` | per iter | `-10*log10(((rgbp-gt)**2*m3).sum()/nval)` | ~0.1% |
| L16 | `oob_frac` | per iter | `((rgbp<0)|(rgbp>1)).float().mean()` — training never clamps, `splat_eval.py` does `clamp(0,1)` | ~0.05% |
| L17 | `dssim_valid_frac` | every 10 | fraction of 11x11 windows fully inside the mask. At ~60% coverage ~40% of windows are zero-vs-zero and score exactly 1.0, so the reported D-SSIM is not comparable to any published value and the effective structural weight on supervised pixels is ~0.12, not 0.2 | ~0.1% |
| L18 | `alpha_in_mask` | per iter | `alpha[mk].mean()` — alpha below 1 inside the mask is a hole, which reads as blur | 0 |
| L19 | `alpha_sky`, `alpha_silhouette` (mean and p95) | per iter | `alpha` over `skyband` and over `sup>0 & bad` pixels. **This is the bloom metric.** Bloom lives in pixels the support mask excludes from the loss, so it is invisible to PSNR, masked L1 and the spectral ratio — all computed *inside* the mask | ~0.1% |

### 4.3 Densification accounting (10)

`splat_metrics.instrument_strategy()` already wraps `_grow_gs`/`_prune_gs` and captures
`n_dupli`/`n_split`/`n_prune`. Extend it.

| # | quantity | cadence | how | overhead |
|---|---|---|---|---|
| L20 | `n_gs` before and after `step_post_backward` | every refine (100) | separates growth from prune inside one event. Our existing 500-iteration logging **aliases** a 100-iteration staircase | 0 |
| L21 | `n_dupli` | every refine | already captured | 0 |
| L22 | `n_split` + `split_path_live` | every refine | measured `n_split = 0` always. `grow_scale3d*scene_scale = 0.304 m` on chunk 2 while `--max_scale` clamps every scale to 0.15 m, so `is_large` is empty and **100% of densification is same-size cloning**. Assert the pair is consistent | 0 |
| L23 | `n_prune` | every refine | already captured | 0 |
| L24 | `n_prune_opa` / `n_prune_scale3d` / `n_prune_scale2d` | every refine | count each boolean mask separately before the OR. In gsplat 1.5.3 the scale paths are gated on `step > self.reset_every` and are defeated anyway by the 0.15 m clamp against a ~3-4.5 m threshold, so essentially all pruning is opacity pruning — and R4 may be crediting opacity reset for an effect that is entirely our own clamp | ~0.1 ms x 31-112 events |
| L25 | `n_selected`, `frac_above_grow_grad2d` | every refine | `(grad2d/count.clamp_min(1) > 8e-4).sum()` evaluated **before** the grow call. This is *the* saturation metric | 0 |
| L26 | `frac_above_split_boundary` | every refine | `(exp(scales).max(-1) > grow_scale3d*scene_scale).mean()` | 0 |
| L27 | `grad2d_pct` (p50..p99.9, max) + 128 log bins, 1e-7..1e-1 | every refine, **inside** the refine branch | `state['grad2d'].zero_()` runs immediately after grow/prune, so a snapshot taken at the iteration boundary measures a partially accumulated window and *looks* like a shrinking distribution. Also: `step_post_backward` returns early past `refine_stop_iter`, so strategy state is stale for the last 25% of training | ~0.5 ms/refine |
| L28 | `vis_count_hist`, `frac_never_visible` | every refine | histogram of `state['count']`. A gaussian never projected in a window cannot densify or be pruned — the second, independent saturation mechanism, and the only one more views can fix | 0 |
| L29 | `post_densify_step_magnitude` | first 10 iters after each refine | `||dtheta||/lr` for appended rows vs existing rows. gsplat zeroes Adam moments for clones but **preserves the step counter**, so with `eps=1e-15` the first update is ~3.16x lr in every group, including opacities at `lr=5e-2` (0.16 in logit space), 31-112 times per chunk | one norm over a slice |

### 4.4 Population distributions (8)

`splat_metrics.distributions()` covers part of this at `dist_every=250`. **Align the
cadence to a multiple of `refine_every`** so heatmap rows are comparable.

| # | quantity | cadence | how | overhead |
|---|---|---|---|---|
| L30 | `opacity_pct` + 64 bins in [0,1] + 16 log bins below 0.02 | every 100 | seeds start as a delta at `init_opa=0.8`; the sub-0.02 bins resolve the export gate | <1 ms |
| L31 | `opacity_logit_pct`, `frac_abs_logit_gt_6` | every 100 | saturated logits have vanishing gradient and are frozen *opaque* — a distinct failure from "dead at low opacity", invisible post-sigmoid | 0 |
| L32 | `scale_min/mid/max_pct` + 96 log10 bins in [-3.5, 0], per sorted axis | every 100 | mark `log10(0.15)`, `0.35*voxel`, `5*voxel` | <1 ms |
| L33 | `aniso_pct`, `frac_needle_50`, `frac_needle_100` | every 100 | seeds start at exactly `1/thin = 8.33`, so "anisotropy = artefact" is inverted here. Use the project's existing **50** threshold, not 30 | 0 |
| L34 | `frac_at_clamp`, `n_clamp_hits` | per iter | count pre-clamp `raw > log(max_scale)` and post-clamp equality | ~0.2 ms |
| L35 | `clamp_momentum` | every 100 | mean `|exp_avg|` of the scales optimiser restricted to pinned rows. `clamp_()` runs **after** `optimizer.step()`, so Adam keeps accumulating outward momentum and the gaussian releases with stored velocity when the gradient reverses. This is what makes "tighter max_scale" an optimisation change, not an output filter | one masked reduction |
| L36 | `quat_norm_pct`, `frac_norm_lt_1e-3` | every 100 | **strictly unrecoverable** (export normalises) and a live NaN mode | <1 ms |
| L37 | `opacity_reset` events: `it`, `n_gs`, `value`, pre/post percentiles, `frac_clipped` | per event | count **actual** resets. gsplat 1.5.3's own guard is dead code (`&` binds tighter than `==`, reduces to `and (0 > 0)`); `splat_train.py` now does the reset itself. Also note the reset clamps to `prune_opa*2 = 0.01`, which is **below** `export_opa` (0.02/0.05) and **above** `prune_opa` (0.005): it prunes nothing immediately and silently deletes at export anything that fails to climb back | two histograms/event |

### 4.5 Gradients and optimiser state (7)

| # | quantity | cadence | how | overhead |
|---|---|---|---|---|
| L38 | `gnorm_{means,scales,quats,opacities,sh0,shN}` | every `grad_every` (100) | after `backward()`, before `step()`; already implemented | ~0.3 ms |
| L39 | `gnorm_{prot,ptr,again,abias}` + per-view row norm | every 100 | only one row is legitimately non-zero per iteration | 0 |
| L40 | `frac_nonzero_grad` | every 10 | `(means.grad.norm(dim=1) > 0).mean()` — with one view per iteration most of a 3.5 M-gaussian chunk gets literally zero gradient. The honest statement of effective batch size | ~0.3 ms |
| L41 | `gn_l1_means`, `gn_dssim_means`, `gn_depth_means`, `cos_photo_depth_*` | every 500 | two extra backwards on the split objectives. `loss_component_share` says which term owns the loss **value**; only this says which owns the **update**, and a persistently negative cosine means the depth anchor is fighting the photometric terms | ~0.5% |
| L42 | `grad_fullbatch` norms + `noise_scale_simple` | 25/50/75/100% of chunk | accumulate over all views without stepping. The only defensible "converged" claim; a flat single-view loss curve is not one | ~30 s/snapshot |
| L43 | `sqrtv_p50/p90` per group | every 500 | `exp_avg_sq`. With `eps=1e-15` a gaussian that drops out of view keeps a tiny `v` and takes an outsized step when it reappears | 0 |
| L44 | `upd_to_wt` per group | every 100 | `||theta_after - theta_before|| / ||theta_before||`. Shows `means lr=5e-5` (absolute, deliberately not scene-scaled) moves geometry by millimetres while `opacities lr=5e-2` moves freely | one clone/100 iters, freed immediately |

### 4.6 Rasteriser internals (3)

All three come free from the `info` dict with `packed=True`.

| # | quantity | cadence | how | overhead |
|---|---|---|---|---|
| L45 | `nnz = info['gaussian_ids'].numel()`, `nnz/n_gs` | per iter | visibility fraction; denominator for "how much does one view supervise" | 0 |
| L46 | `radius_p50/p90_px`, `frac_subpixel` | per iter (summarised every 100) | `info['radii'].max(-1).values`. Note this is conditioned on the drawn view's visible instances, so the analytic footprint (P67) is its unbiased companion | 0 |
| L47 | `tiles = info['tiles_per_gauss'].sum()`, tile imbalance `max/mean` and `p99/p50` from `info['isect_offsets']` | per iter / every 500 | the real work unit; explains why 15k costs 5.5x rather than 3x | ~0.1 ms |

### 4.7 Timing and systems (6)

| # | quantity | cadence | how | overhead |
|---|---|---|---|---|
| L48 | `step_ms` | per iter | `time.perf_counter()` deltas, **no** CUDA sync, buffered | ~1 us |
| L49 | `kernel_ms`, `host_stall_frac` | 1 in 100 | `torch.cuda.Event` pair around the step, `elapsed_time()` read one iteration **later** so the host never blocks. `host_stall_frac = 1 - kernel_ms/step_ms`. Answers "would a faster GPU help" — decisive when `utilization.gpu = 100%` at 110 W of a 575 W cap | ~0.05% |
| L50 | `phase_ms`: upload / forward / loss / backward / optimiser / strategy | 1 in 50 | CUDA event pairs; never read until the next flush or they sync. With 3.5 M gaussians across six parameter groups Adam is a serious candidate for the bottleneck | ~1% at 1-in-50 |
| L51 | `phase_wall_s` for every non-training phase | per phase | `cloud_load` (72.7 M points), `project_cloud` (cKDTree), `support_mask` (182 JPEG decodes + GPU z-buffer + sky/jump masks), `seed_pca`, `dog_carve`, `export_npz`. This is pure overhead before the first iteration and **doubles for R6** | ~20 us/event |
| L52 | `alloc_mib`, `reserved_mib`, `max_alloc_mib`, `frag_mib = reserved-alloc`, `optstate_mib`, `bytes_per_gaussian` | every 100 + every refine | at `sh_degree=2`: 3+3+4+1+3+24 = 38 floats/gaussian x 3 (param + 2 Adam moments) = 456 B. Densification reallocates every parameter and its Adam state, and the strategy calls `empty_cache()` at every refine — fragmentation, not live memory, is what OOMs these runs | microseconds |
| L53 | `rss_gb`, `cpu_pct`, `disk_free_gb`, `metrics_mib`, `metrics_lines` | every 100 | `gts/msks/deps` for 182 views at 1280x720 is ~1 GB of host RAM per chunk, doubling for R6 | microseconds |

### 4.8 Probes and snapshots (6)

| # | quantity | cadence | how | overhead |
|---|---|---|---|---|
| L54 | `probe` curve: `psnr`, `ssim`, `grad_energy_ratio`, `b1_coh`, `b2_coh`, `b1_pow` on a **fixed 24-view** probe set | every 500 | the project's single most important unknown is whether the coherent ratio has converged at 15k or is still climbing. Only a curve answers it, and 5k->15k moved it +57% and still rising. Wrap in `cuda.synchronize()`, log `eval_start_ns`/`eval_end_ns`, **subtract from the training timer** | 24 renders + 4 metrics / 500 iters ~ 0.2% |
| L55 | `probe_holdout` curve on 8 held-out views | every 500 | the train-minus-test gap *as a function of iteration* — the direct test of "is 15k fitting the scene or memorising 2,281 images" | ~0.07% |
| L56 | `probe_view_png_dump`: uint8 PNG of all 32 probe views | every 500 | the iteration axis is the one place where nothing is recoverable without a 23 h retrain. With PNGs **all** post-hoc metrics become plottable against iteration; without them the project is permanently locked to the four scalars in L54. 32 views x 30 checkpoints x ~150 kB ~ 150 MB/chunk; write JPEG q95 for intermediate iterations if space bites | IO outside the timing region |
| L57 | `seed_render`: PSNR/SSIM/`b1_coh` at **iteration 0**, split by train / test / interleaved | once per chunk, before iteration 1 | two jobs. (a) the honest zero-point of every convergence curve. (b) **the leakage probe**: `sh0` is built from the cloud's per-point colour, and that colour came from projecting run2's own camera frames onto the cloud (`colourise_final.py`). Every held-out view's pixels are baked into the initialisation. If seed PSNR is higher on views that contributed colour, the NVS number is contaminated — a one-line reviewer objection to the whole claim | one render pass |
| L58 | `iteration_snapshot_npz` at 500/1k/2k/5k/10k/15k, **chunk 2 only** | log-spaced | lets any later convergence question be answered by rendering instead of retraining: off-path behaviour, needle growth, scale distributions, held-out gap, all vs iteration. ~0.5-1 GB/snapshot, ~6 GB for one chunk | temp+rename |
| L59 | `export_fidelity_delta` | once per chunk at export | render each view twice: from the live full-precision in-memory parameters **including overlap gaussians**, and from the exported npz (float16, core-only, `>export_opa`). Log the per-view delta in `psnr`, `ssim`, `coverage`, `b1_coh`. Either this is measured and declared, or every post-hoc number for R2/R3/R4 is a different quantity from the loss it is compared against | one render pass |

### 4.9 Export, checkpoint and self-protection (4)

| # | quantity | cadence | how | overhead |
|---|---|---|---|---|
| L60 | **`a_gain`, `a_bias`** added to `pose_%03d.npz` beside `views/rot/tr` | per chunk | ~55 kB per full run. The single highest-value one-line change before R5 | 0 |
| L61 | `n_total`, `n_in_core`, `n_in_core_and_opaque`, `export_frac_core`, `export_frac_opacity`, `frac_below_export_opa_at_end`, iterations since last reset | per chunk | the single 0.595 figure conflates benign geometric tiling with a quality filter, and for reset-ON runs the two interact: reset clamps to 0.01, export gates at 0.02-0.05 | 0 |
| L62 | `mid_chunk_checkpoint`: 6 param tensors, **all 12 Adam moment tensors + step counters**, `p_rot`/`p_tr`/`a_gain`/`a_bias` and their optimiser state, strategy state (`grad2d`, `count`, `scene_scale`), numpy + torch RNG state, `it`, `chunk`, arg namespace | every 2500 iters + on SIGTERM | a chunk is 24 min to >2 h; a crash at 90% currently discards all of it, which does not meet "a restart loses nothing". Omit the Adam moments and the resumed run is a *different* optimisation. ~250 MB params + ~500 MB moments, 3-6 s | amortised <0.5% |
| L63 | `numeric_health` (`isfinite` on loss, grads, params) and `instr_fail` counters | every 100 / on failure | **every** logging call wrapped in try/except, counter incremented, first traceback recorded, never re-raised. `torch.quantile` raises above ~16 M elements and 4.7 M gaussians x 3 scale axes = 14.1 M — one metrics call can kill a 23 h run at hour 19. Plus a dry-run mode that exercises every logging path on a 50-iteration chunk before launch | one reduction |

### 4.10 The pre-launch minimum

If time forces triage, these **12** are the ones that cannot be bought later at any
price, in priority order:

1. **L04** holdout + block + probe split file (free, retroactively impossible)
2. **L60** `a_gain`/`a_bias` in `pose_*.npz` (one line)
3. **L37** opacity reset event log with pre/post distributions (R5's whole bloom claim)
4. **L54 + L55 + L56** probe curves and probe PNG dumps (the convergence question)
5. **L57** seed render at iteration 0 (zero-point + leakage probe)
6. **L22 + L24 + L25 + L26** densification accounting and the split/prune audit
7. **L36** quaternion norm (unrecoverable *and* a crash mode)
8. **L19** alpha outside the support mask (the only falsifiable bloom metric)
9. **L59** export fidelity delta (validates every post-hoc number)
10. **L62** mid-chunk checkpoint with Adam moments (the stated requirement)
11. **L63** fail-safe instrumentation + dry run (protects the 23 h)
12. **L03** scene_scale, seed cap and schedule audit per chunk (makes R6 interpretable)

Everything else in section 4 is desirable; these twelve are load-bearing.

---

## 5. Post-hoc analysis (recoverable without retraining)

**114 quantities**, all computable from `splat_out*/chunk_*.npz` + `pose_*.npz` + the
photographs in `splat2/` + the stdout logs. This is how R1, R2, R3 and R4 get figures
without 12 GPU-hours of retraining.

Standing rules for this whole section:

- **One evaluator, one resolution, one mask definition, one `metric_version`.** The
  recorded 20.665 / 20.734 / 20.668 dB and 0.1682 / 0.1796 / 0.2639 came from an
  earlier evaluator; dropping them into a six-run table silently compares protocols.
  Recompute all six runs from the `.npz` files with `splat_eval.py` at one pinned
  config, and have the plotting code **refuse** to mix `metric_version` values rather
  than warn.
- **Resolution is 1280x720** (`splat_train.py --width 1280 --height 720`), *not*
  480x270. At 45-60% coverage that is ~415 k evaluated pixels, not ~58 k. Every erosion
  radius, crop size and `cycles/pixel` band edge must be recomputed at 720p and pinned
  in `eval_manifest`.
- **Focal length is `fx = 841.77`, `fy = 843.98`** (from `splat2/cameras.json`), not
  "~1000 px". A 19% error matters when the comparison is against a +/-4 px shift search
  that gained +0.29 dB at ~1 px.
- **Everything derived from a `.npz` is labelled "exported subset"**: core-only,
  `opacity > export_opa`, float16.
- **Aggregate over views, never over chunks.** Chunks hold different view counts, so a
  mean of per-chunk means silently reweights the corridor.
- **Form every ratio per view, then aggregate.** `mean(a)/mean(b) != mean(a/b)`; the
  first is dominated by bright, high-contrast views.
- **Round to uint8 once**, dump the predictions, and compute everything from the dump.

### 5.1 Keys and covariates (12)

| # | quantity | formula / source |
|---|---|---|
| P01 | `view` | the `i` field of `cameras.json` views; primary key of every per-view record |
| P02 | `s` arc length (m) | `v['s']`, already in `cameras.json`; = `path_arclen(camera centres)` |
| P03 | `chunk_id` | `floor(s/60)` with the tail-merge rule (`edges[-1] = inf`, short final bin merged back) |
| P04 | `dist_to_core_edge_m` | `min(s - c0, c1 - s)` for the owning chunk |
| P05 | `cart_speed_mps` | `ds/dt` from consecutive `(s, t)` in `cameras.json`. 1142 m / 2033 s = 0.56 m/s mean, but the cart stops a lot, so instantaneous speed varies by an order of magnitude |
| P06 | `photo_motion_blur_px` | `exposure_s * (angular rate * f)` for rotation + `exposure_s * speed * f / depth_median` for translation. Read exposure/gain from RealSense frame metadata if the bag carries it; else fit a directional PSF to the photo's own spectrum |
| P07 | `photo_sharpness_absolute` | Laplacian variance, gradient energy and absolute high-band power **of the photograph alone**, plus a JPEG quality factor estimated from the DCT coefficient histogram |
| P08 | mask stages `raw_hit_frac`, `dilated_frac`, `sky_frac`, `silhouette_frac`, `final` | recompute the `splat_train.py` mask builder on CPU per view. Deterministic **only** given the cloud, dog cache and parameters — so hash all three, because the cloud has been rebuilt repeatedly |
| P09 | `coverage_own`, `coverage_eval` | already in `views.jsonl`: `own = (alpha > alpha_thresh) & (person_mask > 127)` |
| P10 | `common_mask_frac`, pairwise mask IoU | intersection of `masks/` across all runs in a figure; `--common_mask_dir` already implements the consumption side |
| P11 | `content_class_id`, `person_pixel_frac` | one semantic segmentation pass over the 2,281 photographs, cached and hashed as fixed metadata. Classes: pavement / foliage / railing-fence / building / signage / water-sky / person. **Never run this while a training job holds the GPU** |
| P12 | `known_defect_region_id` | hand-labelled arc-length intervals, versioned JSON: `fence_occluded` (s~30-90 m, chain-link mesh in LiDAR vs see-through in camera, unrecoverable per record 16), `canopy_close_pass`, `river_facing`, `normal` |

### 5.2 Pixel and structural metrics (10)

| # | quantity | formula |
|---|---|---|
| P13 | `psnr_masked` | `10*log10(1/MSE)` over `eval_mask` pixels, uint8-rounded float32 in [0,1]. State **mean of per-view PSNR** (the convention in every paper here), not PSNR of pooled MSE |
| P14 | `psnr_full` | same over all pixels including sky and river — without it 19.48 dB is incomparable to whole-image published numbers in either direction |
| P15 | `psnr_common_mask` | P13 over the intersection mask; repeat for SSIM, DISTS, GMSD, bands |
| P16 | `psnr_cc_affine` | fit per-channel gain+bias render->photo over `eval_mask` ignoring saturated pixels, recompute. **The only way to put R1-R4 on the same footing as R5/R6**, since their `a_gain`/`a_bias` were never saved |
| P17 | `psnr_cc_quad` | same with a quadratic RGB polynomial (Mip-NeRF 360 protocol) |
| P18 | `ssim_masked` | full SSIM **map**, gaussian window k=11 sigma=1.5 k1=0.01 k2=0.03 float32 [0,1] per channel then averaged, then averaged over `eval_mask` **eroded by 5 px**. Do **not** multiply the images by the mask first |
| P19 | `ms_ssim` | 5-scale, on the largest axis-aligned rectangle >=95% inside the mask, or fixed 256x256 fully-covered crops with the crop set identical across all six runs |
| P20 | `iw_ssim` | information-content-weighted SSIM on the same fixed crops |
| P21 | `mae_masked` | `mean|ren-gt|` over the mask; already in `views.jsonl`. This is a **trained loss term**, so report it as the in-sample control |
| P22 | `delta_e2000` | CIEDE2000 mean over the mask (sRGB, D65), before and after per-view affine CC. Extends "exposure is ruled out" from a scalar brightness bias to hue/chroma drift |

### 5.3 Perceptual metrics (10)

All of these have no pixel-wise form, so they are computed on a **fixed set of
fully-covered rectangular crops** whose coordinates are pinned in `eval_manifest` and
identical across all six runs. Feeding mask-zeroed images to them makes the network see
a black sky with a hard horizon and the score becomes a measurement of the mask.

| # | quantity | notes |
|---|---|---|
| P23 | `lpips_alex` | `lpips 0.10.1`, `net='alex'`, inputs in [-1,1]. Already implemented in `splat_eval.py`. This is what a gsplat reader expects |
| P24 | `lpips_vgg` | the backbone 3DGS / Mip-NeRF 360 / Zip-NeRF tables use. Report both and show the rank flip |
| P25 | `stlpips_alex` | shift-tolerant LPIPS. **Recommended primary perceptual metric**: we have a measured ~1 px pose residual and LPIPS can flip its verdict under a one-pixel shift |
| P26 | `dists` | texture+structure similarity; tolerant of translation, intolerant of blur. The combination this project needs and PSNR lacks |
| P27 | `gmsd` | Prewitt gradient-magnitude similarity map pooled by **standard deviation** over the mask eroded by the kernel radius. Log `gms_mean` separately. Uniform blur raises the deviation more than it moves the mean |
| P28 | `fsim` / `fsimc` | phase congruency + gradient magnitude: "is there an edge here" where GMSD asks "is it as strong" |
| P29 | `psnr_hvs` | DCT-domain MSE with CSF weights on luminance, fully-covered 8x8-aligned blocks. The cheapest way to make PSNR itself see the high-frequency deficit |
| P30 | `nlpd` | normalised Laplacian pyramid distance; decomposes naturally by octave |
| P31 | `vif`, `vifp` | information fidelity: what *fraction* of the reference's information survives — the natural scalar companion to "we reproduce ~20% of high-frequency power" |
| P32 | `flip_mean`, `flip_p95`, FLIP map | NVIDIA LDR-FLIP with declared viewing distance; validated by user study on **rendered** images, and its output is an error image, which is what the qualitative figures need |

Plus `avg_error_geomean` = geometric mean of `MSE = 10^(-PSNR/10)`, `sqrt(1-SSIM)` and
LPIPS (Mip-NeRF convention) — included for reviewer familiarity, never primary, because
all three components are insensitive to this project's actual defect.

### 5.4 Spectral and sharpness metrics (22)

| # | quantity | formula |
|---|---|---|
| P33 | `rapsd_render` | on luminance of the largest fully-covered rectangle: subtract mean, 2D Hann window, `fft2`, `|F|^2`, average into radial annuli **dividing each annulus by its sample count**. Store all 64 bins. Implemented in `splat_eval.radial_spectrum()` |
| P34 | `rapsd_photo` | identical procedure, same crop, window, resolution and `INTER_AREA` resize path |
| P35 | `rapsd_ratio_curve` | `rapsd_render / rapsd_photo` **per view**, then median over views (report mean too) |
| P36 | `rapsd_ratio_bands` | integrate P35 over the 5 log-spaced bands, edges pinned in cycles/pixel, so the new numbers are comparable to the recorded 1.156 / 0.724 / 0.431 / 0.234 / 0.195 |
| P37 | `rapsd_ratio_dc_norm` | P35 divided by its very-low-frequency value, **reported with the normaliser**. An MTF is 1 at DC by definition; our measured low-frequency ratio is 1.156 and the contrast ratio 0.972, so the raw curve carries a global gain unrelated to sharpness and any PSF fit to it is biased |
| P38 | `hf_half_power_freq` | first crossing of 0.5 in P37, by linear interpolation in log frequency — an MTF50 |
| P39 | `mtf50_cpd`, `effective_gsd_cm` | P38 converted to cycles/degree via `f = 841.77` px and to cycles/metre on the surface via per-pixel rendered depth. "Detail finer than 4 cm on the pavement is more than half gone" is actionable; "0.21 cycles/pixel" is not |
| P40 | `psf_sigma_px`, fit `R^2` | least squares `ratio(f) = exp(-2 pi^2 sigma^2 f^2)` on the **DC-normalised** curve over mid-to-high bands |
| P41 | `spectral_slope` | `log(power) = a - beta*log(f)` over the mid band, for render and photo, and their difference. Steeper = band-limited; shallower = injected high-frequency noise |
| P42 | `rapsd_residual` | RAPSD of `(render - photo)` normalised by `rapsd_photo`. Answers "where in frequency does the error live" independently of the ratio curve |
| P43 | `b{1..4}_rho` | Pearson correlation of DoG band-pass render vs photo at sigma pairs (1,2),(2,4),(4,8),(8,16) px. **Already implemented.** The placement term: it rises only if detail lands in the right place |
| P44 | **`b{1..4}_coh`** | `rho^2 * var(render_band)/var(photo_band)`. **THE PRIMARY SHARPNESS METRIC.** Measured: baseline 0.0699/0.2380/0.4686/0.6247 vs 15k 0.0871/0.2796/0.5329/0.6693 |
| P45 | `b{1..4}_incoh` | `(1-rho^2) * var(render_band)/var(photo_band)` — explicit **artifact energy** in image space, the number that makes "the needles are a separate, concurrent defect" a measurement |
| P46 | `grad_energy_ratio` | `mean|Sobel(ren_luma)| / mean|Sobel(gt_luma)|` over the mask eroded 1 px. Cheap enough to use as the live in-training proxy (L54) |
| P47 | `laplacian_var_ratio` | `var(Lap(ren))/var(Lap(gt))`. **Always a ratio** — absolute Laplacian variance across a 1.14 km corridor is meaningless |
| P48 | `tenengrad_ratio` | `sum(Gx^2+Gy^2)` over thresholded pixels, render over photo |
| P49 | `edge_density_ratio` + P/R/F1 | Canny with **fixed absolute** thresholds (not Otsu — adaptive thresholding normalises away the contrast loss being measured), 2 px tolerance |
| P50 | `edge_width_mean_px` | 10-90% intensity rise distance along the local gradient at photo-detected edges, in both images, and the difference. A slanted-edge SFR measurement |
| P51 | `gradient_hist_emd` | 1-Wasserstein between normalised gradient-magnitude histograms. Immune to *any* misalignment, fully sensitive to gradient mass moving toward zero |
| P52 | `band_psnr`, `band_ssim` | matched 5-level Laplacian pyramids, per level, over the downsampled mask. Turns the flat scalar PSNR into a curve that can move |
| P53 | `local_contrast_ratio` | per 16x16 fully-covered block, `std(ren)/std(gt)`; median, IQR and the per-block map |
| P54 | `radial_sharpness_profile` | P46 and `b1_coh` in 5 concentric annuli, centre to corner. Undistortion resampling and lens falloff soften the periphery more than the centre, and the support mask is thinner at frame edges — if the deficit is radially structured, part of it is optics, and the fixed crop set may be unrepresentative |

### 5.5 Artifacts and floaters (6)

| # | quantity | formula |
|---|---|---|
| P55 | `needle_image_energy_frac` | render twice from the exported model: all gaussians, then with `aniso > 50` (and/or `extent > p99`) removed. Report `1 - SSIM` between the two and the fraction of pixels changing by >2/255. Links the parameter-space needle population (aniso p99 90.9 -> 1218.6) to what a viewer sees |
| P56 | `needle_power_attribution` | recompute P36 and P44 on the needle-ablated render. The delta is the artefact's contribution to the spectrum, and it scores R4/R5 on the deliverable rather than on a histogram |
| P57 | `sky_alpha_floater_frac` | within sky/water-labelled pixels **outside** `support_mask`: fraction with `alpha > 0.1` and the mean alpha; plus mean alpha in a band above the canopy line. **The one-number wisp score**, living in exactly the pixels every masked metric excludes |
| P58 | `canopy_alpha_profile` | mean alpha vs pixel offset 0..40 px above a detected canopy silhouette, on a fixed set of 8 canopy views. Bloom as a decay length: 25 px vs 5 px is a figure |
| P59 | `niqe_diff`, `brisque_diff` | NIQE/BRISQUE of render **minus** the same statistic on the photograph, same crop. Never absolute: no-reference metrics reach only 0.4-0.6 correlation with human scores on NeRF MOS data, and they can also penalise over-sharpening, so always pair with the signed spectral ratio |
| P60 | `puzzle_similarity_map` | patch-statistics reference built from the run's training views, scored on held-out and fly-through views. The only cross-reference artifact localiser validated against human artifact maps, and the only one that works where **no photograph exists** |

### 5.6 Model state from the `.npz` (8)

| # | quantity | formula |
|---|---|---|
| P61 | `scale_{min,mid,max}_pct`, `scale_max_hist` | `exp(scales)` sorted per row. Already in `splat_eval.gaussian_stats()` |
| P62 | `opacity_pct`, `opacity_hist`, `frac_faint_*` | `sigmoid(opacities)`. **Truncated at `export_opa`** — the dead and dying population is not recoverable from existing exports |
| P63 | `aniso_pct`, `frac_needle_{50,100,500}`, `flatness_pct`, `volume_pct` | already implemented. Note surfel seeds start at `1/thin = 8.33` |
| P64 | `clone_twin_fraction`, `twin_separation_pct` | cKDTree nearest-neighbour distance excluding self; `frac(d<1e-5)`, `frac(d<1e-3)`, percentiles. `duplicate()` is `cat([p, p[sel]])` with **no positional jitter**, so a clone starts coincident. Measured on chunk 2: 2.37% within 1 mm, none within 10 um — clones separate only to sub-millimetre, and two coincident same-size gaussians add opacity, not spatial frequency |
| P65 | `frac_above_split_boundary` | `(exp(scales).max(-1) > 0.01*scene_scale).mean()`. Measured **exactly 0.000000** on chunk 2 |
| P66 | `footprint_px_analytic`, `frac_subpixel_1px`, `frac_subpixel_2px` | `f * mid_axis / depth_to_nearest_camera`, `f = 841.77`. Covers the whole population, unlike `info['radii']` which is conditioned on one view's visible instances. Median max-axis 0.018 m means the median splat spans ~1.5 px at 10 m |
| P67 | `sh_band_energy` | `||sh0||`, `||shN||` RMS per gaussian and the ratio. We use `sh_degree=2` (9 coefficients) where stock 3DGS uses 3 (16), and `shN` trains at 1/20 the `sh0` rate |
| P68 | `mean_displacement_from_seed` | nearest seed point per gaussian, displacement decomposed **along-ray vs tangential**. "The geometry is already correct, so means LR is absolute not scene-scaled" is a central design claim and this is its direct test |

### 5.7 Geometry against the LiDAR reference (6)

We hold a 72.7 M-point reference at 0.0129 m median spacing — stronger geometric ground
truth than most papers in this space possess — and have never scored the model against
it. Omitting geometric evaluation from a LiDAR-initialised mapping paper is the most
predictable referee complaint available.

| # | quantity | formula |
|---|---|---|
| P69 | `chamfer_l1`, `accuracy`, `completeness`, `precision`/`recall`/`F1` at 2 / 5 / 20 cm | point-to-point distances between gaussian centres and the reference cloud, both directions, inside a visibility crop. **Lead with precision and Chamfer**: recall and F1 rise mechanically with primitive count |
| P70 | `normal_deviation_from_seed` | angle between the gaussian's smallest-axis direction (from the quaternion) and the LiDAR PCA normal of its nearest seed point. Needs the seed KD-tree and `splat_seed.surfel_init` normals retained per chunk |
| P71 | depth suite | `|rendered_ED - lidar_depth|`: `mean`, `rmse`, `median`, `abs_rel`, `delta<1.25`, over valid-LiDAR pixels inside the mask. Report the **median** first, for the alpha-normalisation reason in L14 |
| P72 | `depth_edge_image_edge_f1` | rendered-depth discontinuities vs photo edges, 2 px tolerance. Misaligned boundaries are exactly the halo and feathery-spike artifacts |
| P73 | `depth_target_bleed_frac` | fraction of depth-supervised pixels where the 1-px `scatter_reduce(amin)` z-buffer accepted a point behind the local near surface. Raw LiDAR hits cover only ~23% of pixels, so background bleeds through foreground gaps and the depth **target** is wrong at precisely the fine structures we fail to reproduce. The jump mask catches wide silhouettes, not interior bleed |
| P74 | `view_angle_spread_deg`, `n_views_observing_gaussian`, `observations_per_gaussian` | per gaussian, the max/mean pairwise angle between the viewing directions of views that see it (frustum + depth test), the count of such views, and `(views covering it) x (iters/views)`. **Computable today, with zero GPU training, for run2-only / run1+run2 @1.0 m / run1+run2 @0.5 m** — i.e. R6's entire hypothesis can be *predicted* before the 50 h run. A forward-moving cart on a straight corridor gives almost pure translation along the optical axis, so if the curve barely moves, R6b will not either |

### 5.8 Pose and calibration (6)

All six are free and already on disk in `pose_*.npz` for every trained run.

| # | quantity | formula |
|---|---|---|
| P75 | `pose_rot_deg`, `pose_trans_m` | `norm(rot)*180/pi`, `norm(tr)`; percentiles and the full per-view array |
| P76 | `pose_delta_px` | `rot_rad * 841.77 + trans_norm/median_depth * 841.77` — the same units as the +/-4 px shift search that gained only +0.29 dB |
| P77 | `pose_trans_along_track` / `lateral` / `vertical` | project `tr` onto the track tangent at that view's arc length; report the **mean** (systematic) and std (noise) separately. `cameras.json` records `img_lag: 0.0` while `splat_train.py`'s own docstring says a ~98 ms image timestamp lag was documented and never applied — 5.5 cm of systematic along-track offset at 0.56 m/s. A non-zero mean is a free, GPU-free measurement of a real calibration error. Magnitudes alone cannot see it |
| P78 | `pose_delta_autocorr_length` | 1/e decay length of the autocorrelation of pose components against arc-length separation. Long (metres) = genuine LIO-SAM drift; zero = per-view fitting noise |
| P79 | `pose_delta_vs_sample_count` | final `|rot|`,`|tr|` against how often the view was drawn (the permutation is reproducible: `default_rng(ci)`, reseeded `default_rng(ci+it)` per epoch). `p_rot` is a single `[n_views,3]` tensor so its grad is dense and Adam updates **every** row from stale momentum each step. A flat or inverted trend is corrections leaking into views that never earned them. The same test applies to `a_gain`/`a_bias`, which contaminates the "exposure is ruled out" claim |
| P80 | `overlap_pose_repeatability` | views in the 15 m overlap appear in `sel` for **both** chunk `i` and `i+1` and are refined twice, independently, from zero. Comparing the two solutions across `pose_{i}.npz` and `pose_{i+1}.npz` gives a free repeatability bound on the entire optimisation, from hundreds of duplicated views |

### 5.9 Held-out view sets (6)

| # | quantity | formula |
|---|---|---|
| P81 | `psnr_interleaved_heldout` + full suite | **the cheapest high-value measurement in the project.** `splat_prep.py` harvested 2,281 of 68,651 camera frames at 0.5 m spacing; the ~66,000 discarded frames are posed by the same LIO-SAM track and the same extrinsic, were never seen by the trainer, and share the training run's lighting exactly. Undistort and mask a few hundred of them with the identical pipeline, bin by `dist_to_nearest_train_view_m` (0-0.05 / 0.05-0.1 / 0.1-0.25 m), exclude frames captured below 0.05 m/s (they duplicate a training view), and score. This converts R1-R4 from "reconstruction fidelity only" into runs with a real NVS number, with **zero retraining** |
| P82 | `psnr_crossrun_heldout` | score a run2-trained model against run1's 1,808 views once run1 is registered. Carry the caveat in every caption: run1 at 07:57, run2 at 11:37, so sun angle and shadows differ — read the **colour-corrected** variant, and judge registration by the geometric nearest-neighbour distance (0.66-1.52 m against a 0.0129 m floor), not by this PSNR |
| P83 | `dist_to_nearest_train_view_m`, `angle_to_nearest_train_view_deg` | Euclidean distance between camera centres and the angle between optical axes. The x-axis of the interpolation-to-extrapolation curve, and for R6 the decisive one: a merged-run test view has a near-opposing training neighbour that run2-only can never provide |
| P84 | test-time ladder: `psnr_frozen` / `+pose_opt` / `+pose_app_opt` / `+posthoc_cc` | frozen = raw LIO-SAM pose composed with the extrinsic, no se(3) refinement, no appearance fit — **the headline**, and what a localisation client actually gets. Then optimise only the 6-DoF delta against the photo; then also the 3+3 affine. Report the whole ladder: reporting one rung without naming it is the single most misleading thing this paper could do |
| P85 | `block_holdout_metrics` | metrics vs gap length for the 2 / 5 / 10 m contiguous arc-length gaps in the split file, and vs distance to the gap edge. A corridor map's real use is rendering a pose **between** captures |
| P86 | `offpath_degradation_curve` | from ~40 fixed probe poses, render perturbed cameras: lateral 0.25/0.5/1/2 m, height +0.5/+1/+2 m, yaw +/-5/15/45/90 deg, pitch +/-5/10 deg, split translation-only / rotation-only / combined. Score with P60, P59, `alpha_coverage`, P55 and mean opacity, since no photograph exists. **The delivered video is `splat_fly.py --orient smooth --speed 15`, i.e. a smoothed path at a different speed and orientation from the capture** — poses nowhere in the training set, and where GS is known to fail |

### 5.10 Configuration parity (6)

| # | quantity | formula |
|---|---|---|
| P87 | `single_chunk_vs_merged_delta` | for chunk 2's views, score (a) the chunk-2 model alone, (b) the same chunk inside the merged full map. Record 16 is explicit that a single chunk rendered alone **has holes** and that quality must be judged only on the merged model. Without this delta, "R5 beats R3" may be entirely a coverage artefact |
| P88 | `chunk_overlap_render_agreement` | render each overlap view from chunk `i`'s model and chunk `i+1`'s model and compute PSNR/L1 **between the two renders** (not against the photo). Plus the count of gaussians trained twice. A seam metric for 19 independently optimised overlapping models; the block-partition literature describes this failure and none of it defines a metric |
| P89 | `render_config_parity_delta` | score every view under the **training** raster config (`near_plane=0.2` hardcoded, `far=120`, `absgrad=True`, no opacity filter, `sh_degree` 2) and under the **delivery** config (`splat_fly.py --near 1.5 --min_opa 0.15`, smoothed orientation, `far=150` in `splat_eval.py`). The model that is scored and the model that is shipped are configured differently, and the near plane was raised specifically because close gaussians smear across the frame |
| P90 | `sh_degree_test_sweep` | re-render at `sh_degree` clamped to 0, 1, 2 at **evaluation** time. Two jobs: tests whether view-dependent appearance does real work (forcing degree 0 once changed the cross-run score by 0.00 dB), and exposes a confound — `sh_every=1200` means degree 2 is active for ~52% of a 5k run but ~84% of a 15k run, so the "iterations" ablation silently changes the SH schedule too |
| P91 | `resolution_sweep_metrics` | full suite at 1280x720, 640x360 and 320x180, box-downsampling render and photo identically. If PSNR enters the published 24-27 dB band at half scale, the honest claim becomes "we match published quality at reduced resolution and lose detail above f cycles/pixel" — far stronger than a bare 19.48 dB |
| P92 | `train_eval_config_diff` | a published table diffing `splat_train.py` / `splat_eval.py` / `splat_fly.py`: `far` 120 vs 150, `absgrad` on vs off, `near` 0.2 vs 1.5, `min_opa` 0 vs 0.15, `clamp(0,1)` absent vs present, three different masks (training support mask; eval `alpha>0.9 & person`; `--common_mask_dir`), and whether pose/appearance refinement applies. Any figure placing a training curve and an eval number on one axis needs this reconciled first |

### 5.11 Temporal (2)

| # | quantity | formula |
|---|---|---|
| P93 | `flicker_lidar_warp` | reproject frame `t-1` into frame `t` using **LiDAR** depth (not rendered depth) and the known relative pose; std of the difference over co-visible, static, LiDAR-supported pixels. Warping with the *rendered* depth makes the metric reward bad geometry — a model with flat, wrong depth warps self-consistently and scores as flicker-free. Compute the identical statistic on the recorded camera video as the **noise floor**: the real video flickers too, from auto-exposure and moving leaves |
| P94 | `fovvideovdp_jod` | on segments where the render path follows the recorded trajectory, with declared display geometry. Restrict to near-stationary segments or state the caveat: the reference video carries motion blur, rolling-shutter skew, auto-exposure steps and compression that the render does not, so an unrestricted JOD measures capture-side artefacts |

### 5.12 Systems quantities derived from the traces (8)

| # | quantity | formula |
|---|---|---|
| P95 | energy suite | `energy_wh_trapz_instant`, `_average`, `_rect_left`, `_rect_right`, `energy_gap_wh`, `energy_wh_per_phase`, `energy_per_1k_iters`, `energy_per_million_gaussians`, plus `n_samples`/`n_gaps`/`max_dt`/`trapz_minus_rect_pct` (section 3.3) |
| P96 | power statistics per phase | `mean`, `p05`, `p50`, `p95`, `max`, `std`. **De-duplicate runs of identical consecutive values before computing std** — the driver refreshes at 10-50 Hz, so repeated samples are not independent. Plus `power_idle_w` from a 600 s pre-launch and 300 s post-exit baseline |
| P97 | throttle fractions | the four `clocks_event_reasons` occupancies, `clock_deficit_frac`, `power_headroom_w` (section 3.4) |
| P98 | `n_procs`, `contaminated_window` | from the `procs` list. Mark these windows on every systems figure and exclude them from cost claims |
| P99 | throughput | `iters_per_s = 500/(elapsed_k - elapsed_{k-1})` (recoverable from the stdout `...  {el:5.0f}s` column for R1-R4); `gaussian_updates_per_s = 0.5*(N_k+N_{k-1})*500/dt`; `supported_pixels_per_s = iters_per_s * W * H * support_frac`; megapixels/s |
| P100 | `chunk_wall_s`, `run_wall_s`, `gpu_hours` | from `phase_*` records for instrumented runs; for R1-R3 from the stdout `[38m38s]` per-chunk stamps and the cumulative `== N gaussians so far, 7h37m17s elapsed ==` lines, cross-checked against `chunk_%03d.npz` mtime deltas (verified consistent: chunk_000 23:38:12, chunk_001 23:53:54, chunk_002 00:18:26) |
| P101 | `gaussian_updates_total` | trapezoidal integral of `n_gs` over iteration: `sum 0.5*(N_k+N_{k-1})*(it_k - it_{k-1})`. A workload descriptor, **never** an energy proxy |
| P102 | `legacy_log_parse` | parse `train.log`/`expcap.log`/`exp15k.log`/`expc1.log`/`expc2.log` into `(it, l1, depth, n_gs, cumulative_wall)` and **explicitly record what is not recoverable**: total loss, D-SSIM, app_reg, all distributions, all gradients, all densification counts, all memory, all power |

### 5.13 Statistics, provenance and methodology (12)

| # | quantity | formula |
|---|---|---|
| P103 | `bootstrap_ci` | 10,000-sample bootstrap over views for every run-level mean; 2.5/97.5 percentiles |
| P104 | **`block_bootstrap_ci`** | resample contiguous 30-60 m arc-length blocks with replacement instead. Views are 0.5 m apart on one corridor and adjacent views share most of their pixels and all of their geometry, so the effective sample size is **tens of blocks, not 2,281 views**. The naive bootstrap gives CIs several times too narrow and would declare 0.07 dB significant — the exact opposite of what the paper needs. Report the ratio of block to naive CI width |
| P105 | `paired_bootstrap_ci` | per-view paired bootstrap on identical evaluation view sets. Valid and much tighter than unpaired; `views.jsonl` already holds everything needed |
| P106 | `metric_discriminability_d` | paired Cohen's `d_z` per metric per run-pair, plus paired Wilcoxon p and the sign-test fraction. Turns "PSNR is flat while sharpness moves 57%" into a ranked table of effect sizes |
| P107 | `metric_rank_correlation` | Spearman between every pair of per-view metrics, pooled. Identifies which of the ~60 quality metrics are redundant so a small primary set can be defended without a cherry-picking charge |
| P108 | `multiplicity_adjusted_p` | Benjamini-Hochberg across the metric x run-pair grid (Holm for the pre-registered primaries). ~60 metrics x ~15 pairs at alpha=0.05 yields ~45 false positives by construction |
| P109 | `seed_colour_frame_provenance` | per cloud point or voxel, which camera frame ids contributed colour and how many; hash the set into the manifest. Makes the L57 leakage concern auditable **and fixable** — build a variant cloud coloured from training frames only. Also required for R6: if run1 frames colourise the cloud, a run1-based evaluation set is contaminated too, which would destroy the P82 argument |
| P110 | `evaluator_calibration_offset` | run `splat_eval.py` unchanged on one public scene with a published 3DGS result and report the difference. "19.48 dB versus 24-27 dB published" crosses datasets, resolutions, masks, uint8 handling, SSIM parameters and LPIPS backbones; until the evaluator reproduces one published number the 5 dB headroom claim — the claim the whole project rests on — is unsupported |
| P111 | `per_view_prediction_dump` | uint8 render + alpha + eval mask PNGs for every test and probe view, under `preds/`. A few hundred MB per run that makes metric number 115 free instead of a re-render |
| P112 | `eval_manifest` | `run_id`, model dir, file hashes of the evaluator and `splat_train.py`, `metric_version`, eval `W`/`H`, resize interpolation, `near`/`far`, final `sh_degree`, mask parameter set (`support_dilate`, `band`, `jump_win`, `disc`, `disc_rel`, `alpha_thresh`), split hash, crop-set hash, RAPSD band edges in cycles/px, lpips version+backbone+input range, SSIM parameters, uint8 flag, CC variant, GPU + driver, UTC start/end |
| P113 | `loss_residual_after_view_fixed_effect` | fit `L1_it ~ view_effect[v] + f(iteration)` and report the variance decomposition: what share of per-iteration loss variance is view identity vs optimisation progress. With batch size 1 and raw loss swinging 0.048-0.086 between logged iterations, **this** is the deliverable, not an EMA of the raw trace |
| P114 | `human_2afc_preference` | ~100-200 blind paired crops across the ablation pairs, 5+ observers, two-alternative forced choice against the photograph; score each metric by sign agreement with the human majority. Converts "this metric moves more" into "this metric moves more **and** agrees with viewers" — the only form of the demote-PSNR argument a reviewer cannot refuse. Half a day of human time, zero GPU |

### 5.14 Measurements that need new GPU time (6 scheduled experiments)

Not post-hoc, not in-loop: short runs to be scheduled around R5 and R6. Listed here
because the figure catalogue depends on them and because together they cost ~14 GPU-h
against R6b's 50.

| # | experiment | cost | why it is not optional |
|---|---|---|---|
| X1 | `seed_replicate_std` — retrain the chunk-2 baseline 3-5x changing only the seed | ~75-125 min | **The single most important missing measurement.** The whole ablation table rests on deltas of 0.07 dB and 0.003 dB. Published seed-only replicate studies report 0.05-0.39 dB, +/-0.01-0.10 dB and 0.37 dB mean / 0.72 dB max PSNR spread. `bootstrap_ci` over views does **not** estimate this: it holds the trained model fixed. Without it neither "PSNR is flat" nor "+57% sharpness" is falsifiable. gsplat's backward uses atomicAdd, so even a bit-identical rerun diverges |
| X2 | `component_ablation_matrix` — chunk 2, 5k, one factor per cell: surfel-PCA vs isotropic vs random vs SfM init; `depth_w` 0 vs 0.08; support mask on/off; dog masking on/off; pose refinement on/off; `sh_degree` 0 vs 2 | ~5-6 h, ~12 cells | **The contributions of this project are currently unmeasured.** Surfel initialisation, LiDAR depth supervision and support masking are the methodological claims, and none of R1-R6 varies any of them — the planned runs vary only iterations, capacity, clamps and view count |
| X3 | `baseline_method_metrics` — stock gsplat `DefaultStrategy`, random init, no depth term, no support mask, 30k iters, same views, same evaluator | a few hours | There is no comparison to prior work anywhere. "Our pipeline minus a component" is an ablation, not a baseline. It also reframes the paper honestly: stock 3DGS on a single forward pass at 45-60% coverage will likely do far worse than 19.48 dB, which turns the weakest sentence into the strongest |
| X4 | `densification_matched_control` — chunk 2, 15k iters with `refine_stop_iter` frozen at the 5k run's absolute step (3,750) | ~2 h | Separates "the optimiser needed more steps" from "the strategy needed more growth opportunities". The 5k->15k ablation changed optimisation steps, densification events (33 -> ~112) **and** the SH schedule together |
| X5 | `ablation_chunk_generalisation` — repeat baseline-vs-15k on a canopy-heavy and an open-river chunk | ~5 h | Every ablation is n=1 chunk (s=120-180 m) out of 19, and chunk-to-chunk variation in support coverage and seed density is plausibly as large as the between-run effects |
| X6 | `resume_equivalence_delta` — train 1,000 iters, checkpoint, `kill -9`, resume, compare the next 200 iters against an uninterrupted control | ~10 min | A checkpoint that has never been restored is not a checkpoint. Also measures how much of the divergence is genuine state loss vs gsplat non-determinism, which is the number that captions every figure carrying a restart marker |

---

## 6. Figure catalogue

**87 figures**, numbered 1-87, grouped in eleven themes. This is the deduplicated set:
the ten dimension surveys proposed ~190 figures with heavy overlap (the Pareto plot
appeared five times, the per-chunk heatmap four, the convergence curve three), and
every duplicate has been merged into one entry with the union of its consumers. 87 is
the honest count, not a target.

Conventions for every figure:

- Written as **both** `.png` (300 dpi) and `.pdf` (vector) into `runs/<RUN>/figs/`, by
  `splat_figs.py`, which skips missing inputs with a note instead of crashing.
- Every caption carries: `metric_version`, the number of views, whether the mask is
  own or common, and for single-chunk runs the literal words **"chunk 2 only, not
  comparable to a full-map number"**.
- Every run-level scalar appears with its distribution (violin or CDF) and its
  along-corridor curve beside it. No scalar stands alone for 1.14 km.
- CIs are **block** bootstrap (P104) unless the caption says otherwise.
- Smoothed traces always show the raw data as a light band behind them, with the EMA
  half-life stated in the caption.

Scope column: **per-run** = one instance per run; **cross** = one instance total.

### Theme A — Comparability and provenance (4)

Read these before any other figure. We already fell into the single-chunk-vs-full-map
trap once; this theme exists so a reader cannot.

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 1 | `run-coverage-availability` | What each run actually covers | heatmap | chunk 0-18 / run R1-R6b / cell = trained, not trained, single-chunk, instrumented, has holdout, has appearance params | That R2/R3/R4 are chunk-2-only models with no holdout and no saved appearance affine while R1/R5 are merged 19-chunk maps. The one panel that keeps the whole document honest | P03, L04, L60, P87, P112 | cross |
| 2 | `confound-matrix` | What actually differs between runs | heatmap | run / factor (iters, seed_voxel, reset_every, max_scale, export_opa, views, spacing, SH-active fraction, pose-frozen fraction, refine events, resets, epochs per view, seed cap hit, GPU shared) / changed vs held | That the "iterations ablation" changes six coupled schedule quantities and that R6b changes view count **and halves gradient steps per view**. Any single-cause attribution must survive this table first | L03, P102 | cross |
| 3 | `instrumentation-coverage` | Which metric exists for which run | heatmap | run / metric family / full, partial, absent | Publishes the instrumentation gaps instead of interpolating over them, and prices the decision to replay R1-R4 with instrumentation (~4.5 h) | P102, L02 | cross |
| 4 | `protocol-sensitivity-tornado` | How much each evaluation choice moves the headline | bar | delta PSNR (dB) / choice, sorted by magnitude | That several evaluation choices (masked vs full, own vs common mask, raw vs CC, uint8, LPIPS backbone, mean-of-PSNR vs pooled MSE, train vs held-out, frozen vs test-time optimised, resolution) move PSNR by **more than the ablations do**. The honesty figure | P13-P17, P23, P24, P84, P91, P112 | cross |

### Theme B — Headline quality and distributions (9)

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 5 | `headline-metrics-bars` | Headline comparison of all six runs | grouped bar | run / metric value, five panels (PSNR, SSIM, LPIPS, DISTS, `b1_coh`) / block-bootstrap CI whiskers | The top-line claim: perceptual and coherent-sharpness metrics separate the runs while PSNR does not, with CIs that make "flat" a measurement | P13, P18, P23, P26, P44, P104 | cross |
| 6 | `per-chunk-metric-heatmap` | Per-chunk quality matrix | heatmap | chunk 0-18 labelled by core arc length / metric row, z-scored within row | Which 60 m segments are bad and whether a chunk is bad in every metric or only one. 19 chunks stand in for the 9 scenes of a 3DGS per-scene table | P13, P18, P23, P26, P27, P44, P09, P03 | per-run |
| 7 | `per-view-metric-violin` | Per-view metric distributions | violin | run / per-view value, panel per metric / embedded box, mean marked separately, worst-5% tail annotated with view ids | That the means hide the distributions, and that runs differ in their **tails** where means coincide. A map is judged by its worst stretch | P13, P18, P23, P26, P44, P09 | cross |
| 8 | `per-view-metric-cdf` | Cumulative distribution of per-view quality | CDF | metric value / fraction of views at or below / one line per run | Tail behaviour, which the violin compresses; makes "95% of views exceed X" readable and stochastic dominance visible | P13, P26, P44 | cross |
| 9 | `paired-view-scatter` | Paired per-view comparison, baseline against variant | scatter | baseline per-view value / variant value / y=x line, points coloured by arc length | Whether a variant improves every view a little or a few views a lot. The iterations panel should sit above y=x for `b1_coh` and straddle it for PSNR | P13, P26, P44, P02 | cross |
| 10 | `paired-delta-histogram` | Per-view improvement histogram with sign test | histogram | variant minus baseline per view / count / zero rule, fraction improved and Wilcoxon p annotated | Whether an improvement is consistent. A delta histogram centred on zero with wide tails is not measuring the intervention, whatever its mean says | P13, P26, P44, P106 | cross |
| 11 | `own-vs-common-mask` | Each model's own mask against the common mask | grouped bar | run / PSNR and DISTS panels / own mask vs intersection-of-all-runs, delta annotated | The coverage-fairness correction. If any run gains by scoring a smaller, easier pixel set, this exposes it and the common-mask bars become the admissible numbers | P09, P10, P13, P15, P26 | cross |
| 12 | `coverage-vs-quality` | Does a model score better by rendering less? | scatter | eval-mask fraction per view / per-view PSNR / one colour per run, OLS fit with slope and R^2 | Whether masked PSNR is confounded by coverage. A significant positive slope forbids every cross-run masked comparison that is not on the common mask | P09, P13, P15 | cross |
| 13 | `single-chunk-vs-merged` | The same chunk alone and inside the full map | grouped bar | metric / value / chunk-2 model alone vs chunk 2 inside merged map | The comparison-fairness correction in one panel. Record 16: a single chunk rendered alone **has holes**. Without this, "R5 beats R3" may be pure coverage | P87, P13, P44, P09 | cross |

### Theme C — Sharpness, spectra and artifact energy (12)

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 14 | `rapsd-absolute` | Radially averaged power spectrum, render against photograph | line | spatial frequency (cyc/px, log) / power (log) / render and photo with IQR bands, band edges as rules | That the photograph itself rolls off (JPEG + `INTER_AREA` resize), so a ratio of 1.0 is the ceiling, not perfection. The honest denominator | P33, P34, P07 | per-run |
| 15 | `rapsd-ratio-overlay` | Spectral ratio curves, all runs overlaid | line | frequency (log) / render power / photo power / one line per run, IQR shading, rules at 1.0 and 0.5 | The whole raw-sharpness story as six curves; reproduces 1.156/0.724/0.431/0.234/0.195 as a continuum | P35, P36 | cross |
| 16 | `mtf-physical-units` | Normalised MTF of the renderer, in interpretable units | line | triple axis: cyc/px, cyc/deg, cyc/m on the surface / DC-normalised modulation / per run, fitted Gaussian PSF dashed, MTF50 drop-lines, photo motion-blur ceiling shaded | The sharpness result as a proper MTF, normalised at DC, with the achievable ceiling shown rather than assumed. Converts "20% of high-frequency power" into "detail below X cm on the pavement is lost" | P37-P40, P06 | cross |
| 17 | `coherent-vs-raw-ratio` | Raw power ratio against coherent (correctly placed) ratio | grouped bar | DoG band / ratio / raw and coherent per run, block-bootstrap CIs | **The methodological contribution.** That the raw ratio can be inflated by artifact energy and the coherent ratio cannot — our own documented trap made visible (baseline 0.0699/0.2380/0.4686/0.6247 vs 15k 0.0871/0.2796/0.5329/0.6693) | P36, P43, P44, P104 | cross |
| 18 | `band-rho-bars` | Band correlation, the placement term alone | grouped bar | DoG band / Pearson rho / one bar per run | That rho rises in **every** band from 5k to 15k, which uncorrelated needles could not do. This is the panel that proves the 15k gain is real detail | P43, P104 | cross |
| 19 | `artifact-energy-vs-detail` | Real detail against artifact energy | scatter | incoherent band power ratio / coherent band ratio / one point per view, cluster per run, iso-lines of the raw ratio | That two runs with identical raw ratios can sit in completely different places — one sharp, one needly. Justifies both the primary-metric choice and the R4 clamp | P44, P45, P36 | cross |
| 20 | `needles-and-sharpness-vs-iteration` | Sharpness and needle population co-evolve | dual axis | iteration / left `b1_coh`, right `frac_needle_50` and extent p99 (cm) | Whether every sharpness gain is bought with needles, and at which iteration the population takes off (2.76% at 5k to 20.21% at 15k). Decides whether the clamp must tighten with iteration count | L54, L33, P55 | per-run |
| 21 | `needle-ablation-delta` | What the needles are actually worth, on the image | bar | metric / value / all gaussians vs `aniso>50` removed | Links the parameter-space needle population to what a viewer sees, and scores the R4/R5 clamp on the deliverable rather than on a histogram | P55, P56, P63 | cross |
| 22 | `sharpness-metric-radar` | Every sharpness metric at once | radar | ten metric axes / value normalised so 1.0 = parity with the photograph / one polygon per run | That the sharpness conclusion is not an artefact of one estimator: ten independent measures agree on the ordering | P44, P46-P51, P27, P28, P26 | cross |
| 23 | `edge-profile` | Intensity profile across a railing edge | line | distance across the edge (px) / luminance / photograph plus one line per run, fitted 10-90% rise annotated | The blur made physical: an edge the camera resolves in 1.5 px spread over 4 px by the render, shrinking across runs. The most persuasive single panel | P50, P40 | cross |
| 24 | `psf-along-corridor` | Effective blur kernel along the esplanade | line | arc length 0-1142 m / fitted PSF sigma (px) / one line per run, fit R^2 as point alpha | The spectral deficit as an equivalent blur radius vs position, in the same units as the surfel argument (a 2 cm sphere at 1 m blurs over 17 px) | P40, P02 | per-run |
| 25 | `residual-spectrum` | Where in frequency does the error live? | line | frequency (log) / residual power / photo power / one line per run | That the error budget is high-frequency (missing texture) rather than low-frequency (exposure or gross geometry). Retires the exposure hypothesis independently of the ratio curve | P42 | cross |

### Theme D — Held-out views, generalisation and protocol (8)

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 26 | `holdout-vs-train` | Held-out against training-view quality | grouped bar | run / PSNR, SSIM, LPIPS, `b1_coh` / train vs held-out, R1-R4 greyed "no every-8th holdout" | The train/test gap, and the honest admission that three runs cannot supply one. Converts reconstruction-fidelity claims into novel-view claims | L04, P13, P18, P23, P44 | cross |
| 27 | `holdout-ladder` | The honest novel-view ladder | bar | protocol, left to right: train views, interleaved 0.05-0.25 m, every-8th, 2 m gap, 5 m gap, 10 m gap, lateral 1 m off-path, run1 cross-run / PSNR and DISTS / frozen / +pose / +pose+appearance as stacked increments | The complete protocol ladder in one figure, so no reader can mistake an interpolation number for an extrapolation number, and every test-time optimisation is priced | P81, P85, P84, P82, P86, P26 | cross |
| 28 | `quality-vs-gap-length` | Quality against the size of the hole we ask the model to fill | line | distance to nearest training view (m, log, 0.05-10) / PSNR, DISTS, `b1_coh` / interleaved vs block gaps per run, rule at the 0.5 m training spacing | The degradation law of the map: how far off-capture a client can render before it stops being usable. Nothing else answers this | P81, P85, P83, P26, P44 | cross |
| 29 | `test-time-param-ablation` | How much of the score comes from fitting the test image | bar | protocol (frozen / +se(3) / +appearance affine / +post-hoc CC) / held-out PSNR and DISTS / one group per run | How many parameters were fitted to each scored image. Variant "frozen" is what `splat_fly.py` actually renders and is the only honest novel-view number | P84, P16, P17, L60 | cross |
| 30 | `extrapolation-distance-and-angle` | Quality against distance and angle to the nearest training view | line | distance (m, binned) and angle between optical axes (deg) / metric, binned mean with CI / one line per run | The interpolation-to-extrapolation falloff. For R6 the decisive figure: a merged-run test view has a near-opposing training neighbour that run2-only can never provide | P83, P84, P26, P44, L04 | cross |
| 31 | `offpath-degradation-grid` | Off-path extrapolation: what the fly-through actually renders | heatmap | lateral offset (m) / yaw offset (deg) / cell = Puzzle Similarity artifact score, second panel alpha coverage, delivery path offsets overlaid as markers | That the shipped video renders poses the evaluation set never covers, and how far the model can be pushed before artifacts explode | P86, P60, P59 | per-run |
| 32 | `leakage-probe` | Initialisation leakage: quality before any training | bar | view class (train, every-8th holdout, interleaved, run1) / seed-render PSNR and SSIM at iteration 0 / final trained values as ghost bars | How much apparent novel-view quality was already in the LiDAR cloud's camera-derived colours before optimisation, and whether held-out views are advantaged. A reviewer who notices `sh0` comes from camera-colourised points will ask this | L57, P109 | per-run |
| 33 | `cross-traverse-matrix` | Cross-traverse evaluation matrix | heatmap | evaluated on (run1 views, run2 views) / trained on (run2 only, merged) / cell = colour-corrected PSNR and DISTS | A genuinely held-out score that costs no retraining. The off-diagonal is the real test of whether merging bought generalisation. Caption carries the 07:57-vs-11:37 sun-angle caveat | P82, P16, P26 | cross |

### Theme E — Corridor and chunk structure (8)

Hierarchical 3DGS captures 450 m to several km in 4-46 chunks and has **no** figure of
any metric against chunk index or distance. This theme is the gap.

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 34 | `metric-along-corridor` | Quality along the 1.14 km corridor | line | arc length 0-1142 m / per-view metric, 11-view rolling median, panels PSNR / DISTS / `b1_coh` / one line per run, chunk boundaries as rules, fence stretch (s~30-90 m) and tail (s>1130 m) shaded | Spatial structure no mean can show: the fence region, the seams, the tail, and whether merging run1 helps uniformly or only where run2 was weakest | P13, P26, P44, P02, P03, P12 | cross |
| 35 | `coverage-along-corridor` | Supervision and render coverage along the esplanade | stacked area | arc length / fraction of pixels / raw LiDAR hit, dilation gain, sky removed, silhouette removed, dynamic removed, final evaluated; alpha coverage overplotted | Exactly where the support mask is thin and why. **This figure would have caught the tail-ownership bug at a glance** (the final view rendered at 0.0% alpha) and is a mandatory pre-flight check with a hard assertion that no view falls below 40% | P08, P09, L19, P02 | per-run |
| 36 | `chunk-seam-quality` | Quality against distance from a chunk core boundary | line | signed distance from the nearest core edge (-30..+30 m) / metric, binned mean with CI / one line per run | Whether the 60 m core / 15 m overlap scheme leaves a measurable dip at boundaries. Record 16 asserts "seams: none" from visual inspection; this makes the claim reviewable | P04, P13, P09, P44 | cross |
| 37 | `chunk-overlap-agreement` | Do adjacent chunk models agree where they overlap? | line | arc length / PSNR between chunk `i` and chunk `i+1` renders of the same view / one line per run | Whether 19 independently optimised models agree in their shared 15 m. Low-agreement boundaries predict exactly the artefacts the fly-through shows. A metric the block-partition literature describes but never defines | P88, P80 | per-run |
| 38 | `pose-delta-along-corridor` | Final per-view pose correction along the corridor | line | arc length / rotation (deg) and translation (m) / one line per run, chunk boundaries marked | Where along the esplanade LIO-SAM needed most help, and whether corrections are smooth (drift) or spiky (bad frames). **Available today for R1-R4 from `pose_*.npz`** | P75, P78, P02 | cross |
| 39 | `pose-along-track-systematic` | Learned translation decomposed into along-track, lateral, vertical | violin | component / signed translation (m) / one triple per run, rules at 0.0129 m cloud spacing and the 1 px equivalent | Whether pose refinement is absorbing a **systematic** along-track offset — the signature of the documented ~98 ms image lag never applied, worth ~5.5 cm at 0.56 m/s — rather than isotropic noise. A measured, correctable calibration error | P77, P76 | cross |
| 40 | `pose-repeatability-overlap` | Same view, two independent chunks | scatter | chunk `i` solution / chunk `i+1` solution / rotation and translation panels, identity line | A free repeatability bound on the whole optimisation, from the hundreds of overlap views refined twice from zero. Scatter off the identity line is the noise floor of every pose figure | P80 | per-run |
| 41 | `paired-delta-along-corridor` | Where along the esplanade each intervention helped | line | arc length / paired per-view delta against baseline / one line per run pair, 20 m smoothing with raw points faint, zero rule, defect regions shaded | Whether a gain is uniform or concentrated. The per-chunk heatmap cannot show the **sign and magnitude of a paired difference**, which is what an ablation claim needs | P13, P44, P02, P03, P12, P04 | cross |

### Theme F — Loss and schedule dynamics (8)

No 3DGS paper publishes a loss curve. Everything in this theme requires section 4 and
exists only for R5, R6a, R6b (and for R1-R4 only if they are replayed).

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 42 | `loss-total-vs-iter` | Total training loss against iteration | line | iteration (chunk-aligned; global axis only for the systems variant) / loss (log) / raw light behind EMA, one panel per chunk in the small-multiples variant | Whether the run converges, stalls or destabilises, and whether 15k is still descending past the 5k horizon. Restart and checkpoint events marked so discontinuities are never read as optimisation behaviour | L05, L01, resume/checkpoint records | per-run |
| 43 | `loss-components` | Loss components against iteration | line | iteration / unweighted component value, four stacked panels / L1, D-SSIM, depth (metres), app-reg | Which term is still improving late. Depth in metres is directly interpretable as geometric error | L06-L09 | per-run |
| 44 | `loss-component-share` | Weighted share of total loss by component | stacked area | iteration / fraction of total / four terms | That with `ssim_w=0.2` and `depth_w=0.08` the optimiser is overwhelmingly driven by L1, i.e. the structural term has little authority. Read beside figure 56, because owning the loss **value** is not owning the **update** | L06-L09 | per-run |
| 45 | `train-psnr-vs-iter` | Masked training PSNR against iteration, held-out overlaid | line | iteration / PSNR (dB) / train probe vs held-out probe | That PSNR saturates almost immediately (20.665 / 20.734 / 20.668 across three very different configs) — the insensitivity that forced the spectral metric | L15, L54, L55 | per-run |
| 46 | `all-metrics-vs-iteration` | Every metric against iteration, from the probe PNG dumps | line, small multiples | iteration (log) / value normalised to final / one panel per metric family, R1-R4 endpoints as isolated markers, `iters_to_90pct_final` marked | **The figure that decides whether 30k is worth 46 hours.** Which metrics have converged at 15k and which are still climbing, for all ~60 metrics rather than the four logged live. Exists only if probe renders are dumped as images | L56, L54, P44, P26 | per-run |
| 47 | `train-test-gap-vs-iteration` | Generalisation gap against iteration | line | iteration / train minus held-out in PSNR and DISTS / one line per run, zero rule, divergence point annotated | Whether 15k iterations is fitting the scene or memorising 2,281 images — the direct test of the project's core hypothesis | L54, L55, P85 | per-run |
| 48 | `schedule-timeline` | The schedule as one figure | line + event lanes | iteration / learning rate (log) with event rug lanes beneath | Every scheduled event in one place: **flat LRs with no decay anywhere** (a deliberate deviation from stock 3DGS, because the LiDAR geometry is already right), SH degree steps at 0/1200/2400, pose warmup at 800, refine 500..0.75*iters every 100, resets. A loss figure without these verticals invites a wrong reading | L03, L58, L59, L37 | cross |
| 49 | `null-iteration-timeline` | Zero-gradient iterations: timeline, cost and root cause | dual axis + scatter | iteration / null-iteration rug, cumulative % of run; second panel arc length vs coverage coloured by responsible mask stage | That some iterations draw an empty support mask and train nothing but the appearance regulariser (`L1 0.0000 D 0.000` at it 1000/4000 in the 5k log, 10500/13500 at 15k), how many GPU-hours that costs, and **which mask stage caused it** so it is fixable at prep time | L12, L11, L10, P08 | per-run |

### Theme G — Densification and population (10)

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 50 | `gaussian-count-staircase` | Gaussian count against iteration (true 100-iteration staircase) | line | iteration / count / one line per chunk, bold median, refine start/stop and every reset marked | The real growth curve, and that 500-iteration logging **aliases** it into a smooth ramp when it is 31 (5k) or 106 (15k) discrete jumps | L20, L37, L03 | per-run |
| 51 | `gaussian-count-normalised` | Growth relative to seed count, all runs on one axis | line | fraction of training completed / `n_gs / n_seeds` / one line per run | The saturation headline confound-free: 1.107 (5k), 1.215 (15k), 1.052 (capacity) — a finer seed voxel buys **less** relative growth, because the seeds already fill the space | L20, L03 | cross |
| 52 | `densify-event-bars` | Densification accounting per refinement step | grouped bar | refinement step / cloned, split, pruned (pruned negative) | Exactly what each refinement event did instead of only the net count. Measured: `n_dupli=46,121  n_split=0  n_prune=392` | L21, L22, L23 | per-run |
| 53 | `densify-growth-decay` | Net gaussians added per refinement step | line, log | refinement step / net added (log) / fitted power law annotated | The decay law of densification: whether growth died by schedule or by exhaustion | L20-L23 | per-run |
| 54 | `prune-reason-stack` | Why gaussians were pruned | stacked bar | refinement step / pruned by reason / opacity, 3D scale, 2D scale | That the scale prune paths are **inert** in our configuration (gated behind `step > reset_every`, and defeated anyway by our 0.15 m clamp against a ~3.0-4.5 m threshold), so essentially all pruning is opacity pruning — which means R4 may be crediting opacity reset for an effect that is entirely our own clamp | L24 | per-run |
| 55 | `split-never-fires` | The split branch never fires | histogram | max-axis length (m, log10) / count / one histogram per run, rules at the 0.15 m clamp, `0.01*scene_scale` = 0.304 m (clone/split) and `0.1*scene_scale` (prune) | That 100.000% of the population lies below the clone/split boundary, so `n_split` is identically zero in R1-R6 and **all** densification is same-size cloning. The strongest available mechanistic explanation of the high-frequency deficit, and it makes "raise max_scale or lower grow_scale3d" a first-class experiment rather than a review discovery | P65, L22, L03, P61 | cross |
| 56 | `clone-twin-separation` | Do clones ever separate? | CDF | nearest-neighbour distance (m, log) / cumulative fraction / one curve per training fraction, rule at the 0.0129 m cloud spacing | That `duplicate()` makes coincident twins with no positional jitter and they drift apart only to sub-millimetre (2.37% within 1 mm, none within 10 um). Two coincident same-size gaussians add **opacity, not spatial frequency** — so the +10.6% growth may have bought nothing | P64 | cross |
| 57 | `densification-saturation` | The candidate pool drying up | line + CDF | iteration / fraction above `grow_grad2d=8e-4` (log); companion CDF of the gradient distribution per refinement step coloured by iteration, threshold as a vertical rule | **The saturation figure.** If the fraction decays two orders of magnitude before `refine_stop`, densification stopped for lack of candidates, not lack of iterations — the convincing form of "+10.6%" | L25, L27 | cross |
| 58 | `visibility-and-frozen` | What the optimiser never looks at | histogram + line | times projected in the refinement window / count, one histogram per training quartile; companion line of `frac_never_visible` vs iteration per run | The second, independent saturation mechanism: a gaussian never rendered in a window cannot densify or be pruned. "No candidates because converged" and "no candidates because unobserved" have **opposite remedies**, and only the second is what R6's extra views address | L28, P74 | per-run |
| 59 | `opacity-evolution-and-reset` | Opacity population, reset sawtooth and the export gate | line + heatmap | iteration / opacity percentile fan p1..p99, reset events marked; companion iteration x opacity-bin heatmap with log bins below 0.02 | Whether the reset fires at all (gsplat 1.5.3's guard is dead code; `splat_train.py` now does it itself), how much it clips, how many gaussians the next refinement prunes, how fast opacity recovers, and whether mass is accumulating just above the export threshold | L30, L37, L23, L31, L61 | per-run |
| — | — | *(figure 60 continues the theme)* | | | | | |
| 60 | `scale-aniso-evolution` | Size and anisotropy distributions over training | heatmap + CDF | iteration / log10 max-axis bin, panel per sorted axis; companion anisotropy CDF at 0/25/50/75/100% with a rule at the surfel init value 8.33 | Whether the optimiser shrinks gaussians at all — the only route to higher spatial frequency. A static histogram means extra iterations buy appearance, not resolution. Also where true needles (>>8.33) come from, and whether the clamp is an active constraint or a cosmetic filter | L32, L33, L34, L35 | per-run |

### Theme H — Geometry and depth (6)

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 61 | `depth-error-distribution` | Depth residual distribution, not its mean | violin | iteration decile / `|rendered - LiDAR|` (m, log) / p50/p90/p99 marked | That the reported depth mean (swinging 0.143-0.371 m between adjacent logged iterations) is outlier-driven because `RGB+ED` returns alpha-normalised expected depth, so low-alpha pixels inside the mask give wild values. **The median is the real geometric fidelity number** | L14, P71, L18 | per-run |
| 62 | `geometry-vs-lidar` | Gaussian centres against the LiDAR reference | CDF | point-to-reference distance (m, log) / cumulative fraction / one curve per run, thresholds at 2, 5, 20 cm | Geometric fidelity independently of photometry, with precision/recall/F1 and Chamfer against a 72.7 M-point 0.0129 m reference. The most predictable referee complaint, pre-empted. Lead with precision and Chamfer, since recall rises with primitive count | P69, P70, P61 | cross |
| 63 | `means-displacement-from-seed` | How far the optimiser moved gaussians off the measured surface | histogram | displacement from the seed point (m), decomposed along-ray and tangential / count / one panel per run, rule at 0.0129 m | Whether `means lr=5e-5` (absolute, deliberately not scene-scaled) preserved the LiDAR geometry, and whether displacement is along the view ray where only the depth term constrains it. The direct test of "the geometry is already correct" | P68, L44, L59 | cross |
| 64 | `normal-deviation-evolution` | Angle between gaussian normal and the LiDAR surface normal | violin | training progress (0/25/50/75/100%) / angle to seed PCA normal (deg) | Whether optimisation preserves the surfel initialisation the whole seeding strategy is premised on, or rotates gaussians off the measured surface to fit photometry. A geometry regression PSNR cannot see | P70, L36 | per-run |
| 65 | `footprint-vs-depth` | Projected splat footprint against depth, with the one-pixel line | scatter | distance from camera (m) / projected footprint (px, log) at `f=841.77` / density shaded per run, rules at 1 px and the 2 px Nyquist of the top DoG band | The resolution budget: the median 0.018 m gaussian spans ~1.5 px at 10 m and goes sub-pixel only past ~15 m, so the near field cannot carry the top octave however long we train. Converts the 0.195 ratio from a mystery into arithmetic. Companion panel: `frac_subpixel` vs iteration with `b1_coh` overlaid | P66, L46, L32 | cross |
| 66 | `angular-diversity` | Viewing-angle spread per surface: run2 only against run1+run2 | CDF + polar | max pairwise viewing angle (deg) / cumulative fraction of gaussians; polar companion of covisibility count vs azimuth for pavement, wall, railing, canopy | **The mechanistic case for R6, computable today with zero GPU training.** A forward-moving cart on a straight corridor gives almost pure translation along the optical axis; if the curve barely moves between run2-only and merged, 50 h of R6b will not move either. Predicts which surfaces *can* improve | P74, P83 | cross |

### Theme I — Systems: time, memory, power, energy (10)

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 67 | `step-time-vs-iter` | Per-iteration step time, with refinement and reset events | line | iteration / step time (ms), rolling median + p95 band / event rug | The 2.6x intra-run drift visible in the 15k log (140 s to 365 s per 500 iterations) and the refinement spikes from reallocation plus `empty_cache()` at every refine step | L48, L20, L37 | per-run |
| 68 | `phase-time-breakdown` | Where the time goes inside an iteration | stacked area | iteration / ms per iteration / upload, forward, loss, backward, optimiser, strategy | Whether a 23 h run is rasteriser-bound or **optimiser**-bound. With 3.5 M gaussians across six parameter groups Adam is a serious candidate, and that changes what to optimise next | L50, L20, L47 | per-run |
| 69 | `host-stall-fraction` | Would a faster GPU help? | line | iteration / `1 - kernel_ms/step_ms` / one line per chunk | Whether the 23 h is a Python and kernel-launch problem rather than a compute problem. `utilization.gpu = 100%` at 110 W of a 575 W cap is the launch-bound signature, and only CUDA events can prove it. The figure that turns a cost report into an actionable one | L49, L48 | per-run |
| 70 | `steptime-throttle-attribution` | Attributing the step-time drift | dual axis | wall-clock hours / left step time (ms), right SM clock, power, temperature / throttle-reason occupancy and contention windows shaded | Which of count growth, tile-work growth, GPU contention or power/thermal throttling explains the drift. The throttle bitmask turns the inference into a measurement, and shading contention prevents blaming hardware for a concurrent render job | L48, P97, P98, L20, L47 | per-run |
| 71 | `power-timeline` | Power, clock, temperature and utilisation over the run | line | wall-clock hours / W, MHz, degC, % / phase boundaries as rules, idle baseline shown | That phases differ by hundreds of watts, so a single run mean is meaningless; and where the 575 W cap is or is not reached | P96, L51 | per-run |
| 72 | `power-histogram-by-phase` | Power distribution per phase | histogram | power (W) / density / one panel per phase (cloud load, project, mask build, train, export) | That `cloud_load` and `project_cloud` are single-threaded CPU phases sitting near idle and would dilute the training-phase mean if not separated | P96, L51 | per-run |
| 73 | `energy-cumulative` | Cumulative energy with its integration bracket | line | wall-clock hours / kWh / instant-field trapezoid, average-field trapezoid, left and right rectangle bounds; gap audit annotated | The energy number **with** its uncertainty. If the four integrals disagree by more than 1% the figure carries an error bar; if instant and average disagree by >5% the average must not be quoted alone | P95 | per-run |
| 74 | `memory-vs-iter` | GPU memory over training | line | iteration / GiB / allocated, reserved, peak, fragmentation, plus device `memory.used` | Headroom on the 32 GB 5090 at 3.5-4.7 M gaussians, the reallocation spikes at refinement, and whether **fragmentation** rather than live memory is the OOM risk for the merged 4,500-view run | L52, L20 | per-run |
| 75 | `cost-model` | Step time and memory against gaussian count | scatter | gaussian count (and tile-gaussian pairs) / step time (ms) and peak memory (GiB) / one cloud per run, fitted slope annotated | The empirical scaling constant for this scene — what lets R6b's 50 h and its memory ceiling be **predicted** before launching it | L48, L20, L47, L52 | cross |
| 76 | `run-time-energy-budget` | Where the 23 hours and the kilojoules went | stacked area | wall-clock hour / left time share by phase, right cumulative kJ / contention windows hatched | The split between the training loop and everything else: cloud load, 72.7 M-point KD-tree projection, voxel downsample, surfel PCA, dog carve, 182 JPEG decodes + mask build per chunk, export. For R6 the per-view setup doubles, which is the part of the 50 h estimate most likely to be wrong | L51, L50, L53, P95 | per-run |

### Theme J — Cost-quality frontiers, statistics and metric methodology (6)

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 77 | `quality-cost-pareto` | Quality against the compute it cost | scatter, 3 panels | GPU-hours (log), energy (kWh), exported gaussian count (M) / `b1_coh` and PSNR / one labelled point per run annotated with iters and view count, Pareto frontier, projected 30k point with CI | **The decision figure**: whether the next spend is iterations, views or a second capture. Prices the recorded 24m17s / 1h26m / 2h13m against 0.1682 / 0.1796 / 0.2639, and shows capacity costing 3.5x for +0.07 dB. No 3DGS paper reports energy | P95, P100, P101, P44, P13, L20 | cross |
| 78 | `marginal-return-by-lever` | Quality gained per additional million gaussians, per lever | bar | lever (iterations, seed density, views) / delta `b1_coh` per million gaussians added / error bars across chunks | The decisive saturation statement: iterations moved coherent sharpness far more per gaussian than halving the seed voxel did. Capacity is not the binding constraint | L20, L25, P44, P104 | cross |
| 79 | `seed-noise-floor` | The noise floor: replicate spread against ablation effects | box | metric / value centred on the baseline mean / box = spread across 3-5 identical-config seed replicates, markers = measured R2/R3/R4 deltas, shaded band = block-bootstrap CI of a single run | **Whether a 0.07 dB difference is a result.** Without this the ablation table is not publishable: published seed-only studies report 0.05-0.72 dB PSNR spread and our headline deltas are 0.069 dB and 0.003 dB | X1, P13, P44, P104 | cross |
| 80 | `ci-width-naive-vs-block` | Confidence intervals under spatial autocorrelation | bar | metric / 95% CI half-width / i.i.d. bootstrap over views vs block bootstrap over 60 m blocks, ablation deltas as horizontal rules | That the naive bootstrap would declare 0.07 dB significant and the block bootstrap does not. Pre-empts the reviewer who notices 2,281 views on one corridor are not 2,281 independent samples | P103, P104, X1 | cross |
| 81 | `significance-and-effect-size` | Which run-pair differences are real, and which metric sees them | heatmap + forest | run x run with Wilcoxon p above the diagonal and Cohen's `d_z` below, one panel per metric; companion forest plot of `|d_z|` with CI ranked over ~25 metrics, one panel per run pair, BH-adjusted significance marked | Licenses or forbids every pairwise claim in the paper, and ranks the metrics by how reliably they separate models that visibly differ. The PSNR panel should be almost entirely non-significant while the coherent and DISTS panels are not — which is the whole argument as a matrix | P106, P108, P104 | cross |
| 82 | `metric-agreement-and-orthogonality` | Which metrics are redundant, and does PSNR carry sharpness information? | heatmap + scatter | metric x metric Spearman, hierarchically clustered; companion scatter of per-view PSNR against per-view `b1_coh` with marginals and rho per run | That the ~60 metrics form three blocks (pixel-wise, learned-perceptual, sharpness), so a small primary set is defensible and the 87 figures are not 87 copies of one number — and that **within a run PSNR and coherent sharpness are nearly uncorrelated**, which is the answer to "why is PSNR not your headline" | P107, P13, P44 | cross |

With figure 83 below, theme J also carries the human-agreement panel.

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 83 | `metric-human-agreement` | Which metric agrees with a human | bar | metric, ranked / fraction of 2AFC pairs where the metric's sign matches the human majority, chance line at 0.5 / observer-bootstrap error bars, second panel PLCC/SROCC against preference rate | The empirical licence to demote PSNR. Converts "the literature says DISTS correlates best" into "on **our** crops, PSNR agrees with viewers 55% of the time and the coherent ratio 86%" | P114, P13, P26, P25, P44, P27 | cross |

### Theme K — Qualitative image grids (4)

| # | id | title | kind | x / y / series | settles | consumes | scope |
|---|---|---|---|---|---|---|---|
| 84 | `qualitative-error-grid` | Photograph, render, FLIP error map, residual, gradient pair, mask | image grid | column = photo, render, FLIP, signed residual, photo gradient, render gradient, eval mask / row = eight views chosen by a **fixed rule** (median, 10th and 90th percentile PSNR, plus one each from the fence stretch, dense canopy, paving checkerboard, a facade, the tail) | The qualitative backbone, with a stated selection rule so it cannot be read as cherry-picking, and a perceptually calibrated error map instead of a scaled absolute difference | P32, P13, P09, P11, P111 | per-run |
| 85 | `crop-comparison-grid` | Matched crops across all runs | image grid | column = photo, R1, R2, R3, R4, R5, R6a, R6b / row = six **pre-registered** 128x128 crops (railing balusters, paving checkerboard, tree canopy, signage text, brick coursing, chain-link fence) / per-crop DISTS and `b1_coh` printed in each cell | The figure a 3DGS reviewer looks for first, with numbers in the cells so it is not purely an appeal to the eye. Crops pinned in the manifest **before** the results are seen | P111, P26, P44 | cross |
| 86 | `worst-views-and-failure-modes` | The twenty worst views, and the four named failure modes | image grid | column = photo, render, FLIP map, Puzzle Similarity map, sky-alpha map / rows = the 20 lowest-DISTS views ranked, then one row each for fence/ball-courts (s~30-90 m), canopy wisps, river-facing stretch, near-field smear at the near plane / each row annotated with arc length, chunk, coverage, pose delta and dominant content class | Failure-mode **taxonomy** rather than anecdote, with honest disclosure of the known-unfixable cases and numbers attached. If all 20 share one chunk or one content class, that is the next thing to fix — and it documents why those arc-length ranges are excluded from the headline means | P26, P60, P32, P02, P03, P09, P75, P11, P12, P57 | per-run |
| 87 | `bloom-progression-and-sky-floaters` | Bloom over training, and floaters where nothing was supervised | image grid + line | columns = 10/30/50/75/100% of training (and photo, render, rendered alpha, alpha inside the sky mask for the floater panel) / rows = configuration (reset off / reset on) and the worst five views by sky-alpha floater fraction / companion alpha-halo decay profile above the canopy silhouette | The white-wisp defect, localised and scored, in the pixels every masked metric deliberately ignores — and whether opacity reset plus the tighter clamp removes it. **The metric that should judge the R4/R5 fix**, since raising `min_opa` to 0.45 removed 19% of gaussians without touching the wisps | P57, P58, L19, L37, L30, L58 | per-run |

### Theme L — Per-content-class and semantic (not counted separately)

Two panels that live inside figures 6 and 86 rather than standing alone, kept here so
their metrics are not orphaned: per-content-class metric bars (pavement, foliage,
railing/fence, building, signage, water/sky, person, with class pixel share annotated,
consuming P11 and P88-P89) and the rendered-vs-photo semantic confusion matrix. The
first likely reframes the whole paper from "the map is blurry" to "thin and non-rigid
structure is blurry, hard surfaces are near parity"; the second is the quantitative
statement of the fence-instead-of-ball-courts failure. If either proves to carry the
argument on its own, promote it and the count becomes 88 or 89 — stated here so the
number stays honest either way.

---

## 7. Per-run versus cross-run breakdown

Of the 87 figures, **37 are per-run** (one instance per run) and **50 are cross-run**
(one instance total). The per-run 37 split into two populations:

- **13 are post-hoc per-run figures** — they need only `chunk_*.npz`, `pose_*.npz`, the
  photographs and the stdout log: figures 6, 14, 24, 31, 32, 35, 37, 40, 61, 64, 84, 86,
  and the sky-floater half of 87.
- **24 are in-loop per-run figures** — they need section 4 and cannot be made for an
  uninstrumented run at any price: figures 20, 42, 43, 44, 45, 46, 47, 49, 50, 52, 53,
  54, 58, 59, 60, 67, 68, 69, 70, 71, 72, 73, 74, 76.

### Figure instances per run

| run | what it is | per-run figures it gets | why |
|---|---|---|---|
| **R1** baseline full map, 19 chunks, 5k | trained, uninstrumented | **15** (13 post-hoc + 2 degraded) | Degraded: figure 50 only at 500-iteration resolution from stdout (aliases the 100-iteration staircase); figure 76 only as per-chunk wall times from the `[38m38s]` stamps and `.npz` mtimes |
| **R2** capacity, chunk 2, `seed_voxel 0.014` | trained, uninstrumented, **single chunk** | **10** | Figures 6, 35 collapse to one column; 37 and 40 are impossible (no adjacent chunk model) |
| **R3** iterations, chunk 2, 15k | trained, uninstrumented, **single chunk** | **10** | as R2 |
| **R4** artifact fix, chunk 2 | training now, launched **without `--metrics_dir`** and **sharing the GPU** with its sibling | **10** | as R2, and its power/energy/step-time figures (70-73, 76) are invalid for cost comparison and must be marked so |
| **R5** full map 15k + fixes | about to launch, fully instrumented | **37** | the reference run |
| **R6a** merged, 1.0 m, ~2,281 views | after R5, fully instrumented | **37** | |
| **R6b** merged, 0.5 m, ~4,500 views | after R6a, fully instrumented | **37** | |

**Total rendered figure instances: 206** = (3 x 37) + 15 + (3 x 10) + 50.

### Figures that exist exactly once across all runs

The 50 cross-run figures are, by number: 1-5, 7-13, 15-19, 21-23, 25-30, 33, 34, 36, 38,
39, 41, 48, 51, 55, 56, 57, 62, 63, 65, 66, 75, 77-83, 85.

These are where the paper's claims actually live. In particular, these seven **cannot be
made at all** without the scheduled experiments of section 5.14, and each is
load-bearing:

| figure | blocked on | without it |
|---|---|---|
| 79 `seed-noise-floor` | X1 (3-5 seed replicates, ~2 h) | "PSNR is flat" and "capacity gave +0.07 dB" are both unfalsifiable |
| 80 `ci-width-naive-vs-block` | X1 + P104 | the CIs are several times too narrow and declare noise significant |
| 2 `confound-matrix` (R6 column) | L03 recorded at R6 launch | R6b's result is uninterpretable: more views **and** half the gradient steps per view |
| 55 `split-never-fires` | P65 (free, today) | the strongest mechanistic explanation of the sharpness deficit is missing |
| 66 `angular-diversity` | P74 (free, today, no GPU) | R6's hypothesis is asserted rather than predicted, before spending 50 h on it |
| 83 `metric-human-agreement` | X? (half a day of human time) | demoting PSNR rests entirely on correlations measured on other datasets |
| 77 `quality-cost-pareto` | exclusive-GPU telemetry for every compared run | the figure that decides the next spend is built on contaminated power data |

Two further cross-run figures are blocked on experiments that are cheap and currently
unplanned: the component ablation (X2, ~5-6 h) which is the **only** evidence that
surfel init, LiDAR depth supervision and support masking are worth anything, and the
stock-gsplat baseline (X3) without which there is no comparison to prior work at all.
Five to six GPU-hours there is worth more to the write-up than the 50 h R6b run.

---

## 8. Pitfalls

### 8.1 The comparison-fairness trap (we already fell into this)

1. **Single-chunk models are not comparable to full-map models.** R2, R3 and R4 are
   chunk-2-only; R1 and R5 are 19-chunk merged maps. Export is core-only, so a lone
   chunk has holes wherever its cameras see ground owned by a neighbour — record 16 is
   explicit that quality must be judged only on the merged model. **Fix:** restrict all
   cross-run comparison to chunk-2 core views, use the identical restricted view list
   for every ablation, measure `single_chunk_vs_merged_delta` (P87), and never place an
   ablation number in the same column as a full-map number without the disclosure of
   figure 1.
2. **Export closes at both ends.** Chunked export by ownership drops anything outside
   the union of the cores, which is how the last 15 m of the esplanade vanished and the
   fly-through tail rendered as empty sky. The per-view alpha-coverage sweep caught it
   (80.5% -> 82.2%) because it is one number per view. **Fix:** figure 35 is a mandatory
   pre-flight check on every run before any quality metric is computed, with a hard
   assertion that no view falls below 40% coverage.
3. **Different masks mean different pixel populations.** With 45-60% of pixels supervised
   and alpha coverage varying per run, a model that renders less of the frame posts a
   better masked PSNR for free. **Fix:** own-mask and common-mask versions of every
   cross-run number, plus pairwise mask IoU and the PSNR-vs-coverage slope. If the slope
   is significantly non-zero, only the common-mask numbers are admissible.
4. **Re-using the old ablation numbers.** 20.665 / 20.734 / 20.668 dB and
   0.1682 / 0.1796 / 0.2639 came from an earlier evaluator at an earlier resolution with
   an earlier mask definition. **Fix:** recompute all six runs with one evaluator, one
   resolution, one mask, one `metric_version`, from the `.npz` files that are all on disk.
5. **Averaging over chunks instead of over views** silently reweights the corridor and
   lets one sparse chunk dominate. **Fix:** aggregate over views for every headline
   number; show the per-chunk breakdown separately with its view counts printed.
6. **GPU sharing destroys cost comparability.** Power and utilisation are device-wide.
   The two runs on the GPU right now (`splat_c1`, `splat_c2`) cannot be cost-compared to
   each other or to anything else. Identical 500-iteration blocks already took 140 s in
   one run and 509 s in another. **Fix:** `guard_exclusive`, the `SHARED` manifest stamp,
   `n_procs` logged with every telemetry sample, and contended windows hatched on every
   systems figure and excluded from every cost claim.

### 8.2 Protocol and honesty

7. **Reporting train-view reconstruction as novel-view synthesis.** R1-R4 trained on
   every one of the 2,281 views, so 19.48 dB and the three 20.6x numbers are
   reconstruction fidelity. Published 24-27 dB figures are held-out. The "5 dB headroom"
   claim currently compares unlike quantities and the true gap is **wider**. Fix: L04
   before R5 launches, "no holdout" printed in the R1-R4 cells, and the interleaved
   discarded frames (P81) used to give the already-trained runs a real NVS number.
8. **Every-8th at 0.5 m spacing is nearly vacuous.** Removing one view in eight leaves
   its neighbours 0.5 m away with ~90% pixel overlap. Expect a train-test gap near zero
   and do **not** read it as good generalisation. The contiguous 2/5/10 m block gaps are
   the real test, and they must be in the split file before launch.
9. **Scoring held-out views with parameters fitted to them.** A test view with its own
   optimised se(3) **and** its own `a_gain`/`a_bias` has twelve parameters fitted to the
   image being scored. Report the full ladder and make the frozen number the headline;
   never report one rung without naming it.
10. **Seed colours leak the evaluation images.** `sh0` comes from the cloud's per-point
    colour, produced by projecting run2's own camera frames onto the cloud. Every
    held-out view's pixels are in the initialisation before iteration 1. Minimum: the
    iteration-0 probe split by view class (L57). Better: a cloud coloured from training
    frames only (P109). For R6 this also threatens the P82 cross-traverse argument.
11. **"19.48 dB versus 24-27 dB published" is not a comparison.** It crosses datasets,
    resolutions, masks, uint8 handling, SSIM parameters and LPIPS backbones. Calibrate
    the evaluator on one public scene (P110) or drop the number from the abstract.
12. **The scored config is not the shipped config.** Training rasterises at
    `near_plane=0.2`, `far=120`, `absgrad=True`, no opacity filter; delivery uses
    `--near 1.5 --min_opa 0.15` on a smoothed path at 15 m/s; `splat_eval.py` uses
    `far=150` and `clamp(0,1)`. Publish the diff (P92) and score both (P89).
13. **Cherry-picked crops and views.** With 2,281 views and six runs, any conclusion can
    be illustrated. Pin the crop coordinates and the view-selection rule in the manifest
    **before** looking at the results, and print the rule in the caption.
14. **The primary metric must be pre-registered.** ~60 metrics x ~15 run pairs at
    alpha=0.05 gives ~45 significant results by chance. Declare the primaries —
    `b1_coh`/`b2_coh`, DISTS, ST-LPIPS, PSNR for comparability — in the manifest before
    R5 finishes, and apply Benjamini-Hochberg. Otherwise "we demoted PSNR because it did
    not move" is indistinguishable from choosing the metric that told the preferred story.

### 8.3 The metrics themselves

15. **The raw spectral ratio rewards the defect.** 5k->15k raised hi-freq power
    0.168 -> 0.264 while the >50:1-anisotropy population grew 2.76% -> 20.21%. A power
    ratio cannot tell real texture from artifact energy, and `spectral_slope` is too weak
    to catch it because needles are structured, not white. **The coherent ratio is
    primary; the raw ratio appears only beside its incoherent complement.** We were one
    step from spending 23 GPU-hours optimising a metric that rewards the defect.
16. **An MTF must be normalised at DC.** Our low-frequency ratio is 1.156 and the
    contrast ratio 0.972, so the raw curve carries a global gain unrelated to sharpness;
    fitting a Gaussian PSF to it returns a biased sigma and an `R^2` that absorbs the
    offset, and any exposure change then masquerades as a sharpness change.
17. **Masked SSIM computed on masked images is invalid as a metric.** `ssim(ren*m, gt*m)`
    manufactures a step edge at every mask boundary and the 11x11 window drags it 5 px
    inward. Compute the full map on unmodified images and average over the eroded mask.
    Same for GMSD and every windowed metric.
18. **The D-SSIM loss term is diluted by the mask.** At ~60% coverage ~40% of windows are
    zero-vs-zero and score exactly 1.0, so the reported value is incomparable to any
    paper's and the effective structural weight on supervised pixels is ~0.12, not 0.2.
    Our kernel is also `F.avg_pool2d` (a box filter), not 3DGS's Gaussian window — so
    calibrate that offset once and state it.
19. **LPIPS, DISTS and MS-SSIM cannot take a mask at all.** Zeroing the unsupervised
    region makes the network see a black sky with a hard horizon. Use fixed
    fully-covered crops, identical across all six runs, and report the crop coverage
    fraction.
20. **RAPSD without a window, or on a zeroed image, is garbage.** An unwindowed FFT puts
    the border discontinuity into every radial bin; FFT-ing a mask-zeroed image measures
    the mask. Mean-subtract, Hann window, largest fully-covered rectangle, and divide
    each annulus by its sample count.
21. **Averaging ratios wrong.** `mean(a)/mean(b) != mean(a/b)`; the first is dominated by
    bright, high-contrast views. Per-view ratio first, then median over views. Likewise
    state whether run-level PSNR is the mean of per-view PSNRs or the PSNR of pooled MSE.
22. **Laplacian variance and Tenengrad as absolute numbers are meaningless** across a
    1.14 km corridor — ordering views by them just orders them by how textured the scene
    is. Always a per-view ratio to the matched photograph on identical pixels.
23. **No-reference scores are not quality.** NIQE and BRISQUE are trained on natural
    photographs and a distortion set containing no splat artifacts, and reach only
    0.4-0.6 correlation with human scores. Report only as a difference from the
    photograph's own score, and never as monotone in sharpness — they also penalise
    over-sharpening, so a wisp-ridden render can beat a smooth one.
24. **PSNR with a one-pixel pose residual is the wrong instrument**, which is why DISTS
    and ST-LPIPS are primary and why the shift-search-optimal value is reported as a
    bound beside the raw one.
25. **Using the trained loss as the headline.** L1 and SSIM are in-sample by
    construction; a variant that improves them may be fitting the loss. Label the
    in-sample controls as such in the table header.
26. **Resolution and interpolation not pinned.** Band edges are in cycles per **pixel**,
    so evaluating one run at training resolution and another at fly-through resolution
    produces differences that look like quality. Refuse to merge metric records whose
    manifest resolution differs.
27. **Unspecified SSIM parameters and LPIPS backbone.** skimage, torchmetrics and dm-pix
    disagree on window, data range and rescaling; VGG and AlexNet can reorder the runs.
    Pin everything in `eval_manifest` and show the rank-flip panel.

### 8.4 The reference arm is not ground truth

28. **The photographs are JPEG and have been low-passed twice** (JPEG, then `INTER_AREA`
    resize), and JPEG adds 8x8 block structure that contaminates the top radial bins. A
    ratio of 1.0 is the ceiling, not perfection. Measure the reference's own spectrum
    against a lossless re-decode of a handful of frames and plot absolute spectra.
29. **The photograph has its own PSF and it is not constant.** The cart averages
    0.56 m/s but stops a lot, so motion blur varies by an order of magnitude; the
    RealSense stream is rolling-shutter and auto-exposed; undistortion resampling
    low-passes the periphery. The render has none of these. So the spectral ratio is
    partly a map of how blurry the photograph was, and any change in the view population
    changes the ratio. Hence P05, P06, P07 and figure 54.
30. **run1 changes the denominator, not just the numerator.** run1 at 07:57, run2 at
    11:37: different exposure, shadow contrast and therefore different photograph
    high-frequency content. An R6 spectral gain could be partly a softer reference arm.
    Report photo-side absolute sharpness per run and compute R6 metrics on the run2 view
    subset as well as the pooled set.
31. **run1-versus-run2 PSNR does not measure registration.** Surfels fitted from one side
    do not render correctly from the other, and the sun moved 3h40m. Judge registration
    by the geometric nearest-neighbour distance (0.66-1.52 m against a 0.0129 m floor);
    use cross-traverse PSNR only colour-corrected and only as a rendering-generalisation
    number, with the caveat in every caption.
32. **Pedestrians are unmasked on a pedestrian esplanade.** Only the robodog is removed,
    and OWLv2 recall is ~85% near, ~26% across the run. Moving people are
    unreconstructable, depress PSNR, and inject uncorrelated high-frequency power into
    the **photo** spectrum, depressing the ratio. Every headline metric needs a
    person-excluded variant and a reported person pixel share.
33. **The fence region cannot respond to any intervention and it is in the mean.** Record
    16: the ball courts at s~30-90 m are unrecoverable because the LiDAR sees the
    chain-link mesh and the camera sees through it. Declare the intervals, report with
    and without, and show the case explicitly.
34. **The support mask is a dilated proxy.** `support_dilate=15` px against a ~21-23% raw
    hit rate, so "LiDAR-backed pixels" overstates it and eroding by the 5 px SSIM window
    does not undo a 15 px dilation. Report raw-hit and dilated fractions per view and
    provide a strict raw-hit-only variant of the headline metrics.
35. **The LiDAR depth target has an unquantified error budget.** It is a 1-px
    `scatter_reduce(amin)` z-buffer with no occlusion handling, so background bleeds
    through foreground sampling gaps precisely at the fine structures we fail to
    reproduce. The jump mask catches wide silhouettes, not interior bleed.
36. **The colour pipeline and transfer function are never declared.** PSNR, SSIM,
    delta-E and every spectral statistic differ between sRGB and linear light, and the
    RealSense applies its own auto-white-balance and auto-exposure that drift along the
    run. Those per-frame parameters, not an aggregate brightness bias of +0.0005, are
    what settle the exposure question.

### 8.5 Implementation traps in our own code

37. **The exported model is not the trained model.** float16, core-only, above
    `export_opa`. Every `.npz`-derived distribution is an *exported subset* and is biased
    low on faint needles by construction, so the project's own 2.76% -> 20.21% needle
    measurement **understates** the trained population.
38. **`a_gain`/`a_bias` are learned and discarded**, so several "post-hoc OK" claims are
    self-contradictory: without them no post-hoc render reproduces a training-time image.
    For R1-R4, report post-hoc metrics only in colour-corrected form, which absorbs the
    missing affine by construction.
39. **`quats` are normalised at export**, so quaternion norm is unrecoverable, and
    unnormalised training for 15k steps with no weight decay makes `F.normalize` a live
    NaN source.
40. **Reading strategy statistics after the refine branch gets zeros.**
    `state['grad2d'].zero_()` and `state['count'].zero_()` run immediately after
    grow/prune. Snapshot inside the branch. And `step_post_backward` returns early past
    `refine_stop_iter`, so any "gradients flatten at the end" conclusion drawn from
    strategy state in the last 25% is an artefact of the early return.
41. **Densification destroys gaussian identity**, so any per-gaussian trajectory needs an
    explicit `int64` id array threaded through duplicate/split/remove — otherwise only
    aggregate distributions are measurable.
42. **The split branch never fires and the scale prune paths are inert.**
    `grow_scale3d*scene_scale = 0.304 m` against a 0.15 m clamp; `prune_scale3d*scene_scale`
    is ~3.0-4.5 m against the same clamp; `prune_scale2d` additionally needs
    `refine_scale2d_stop_iter > 0`, which is 0. So R4's effect may be entirely our own
    clamp, not opacity reset.
43. **Enabling `--reset_every` also activates a different code path**: `_prune_gs` gates
    its scale prunes on `step > self.reset_every`, so the "off" convention
    (`reset_every = iters+1`) suppresses them and setting 1500 or 3000 enables them.
    Attribution without `n_prune_by_reason` is guesswork.
44. **Reset clamps to 0.01, above `prune_opa` 0.005 and below `export_opa` 0.02/0.05.**
    So a reset prunes nothing immediately and silently deletes at export anything that
    fails to climb back. Also `reset_opa` zeroes the opacity Adam moments, restarting the
    largest learning rate in the model from cold, and `pause_refine_after_reset` is 0
    while the strategy does not even know the reset happened.
45. **Cloned gaussians take a ~3.16x oversized first step** in every group, because
    gsplat zeroes their Adam moments but preserves the step counter and `eps=1e-15`.
    31-112 events per chunk, including opacities at `lr=5e-2`.
46. **`clamp_()` runs after `optimizer.step()`,** so Adam keeps accumulating outward
    momentum for pinned gaussians and they release with stored velocity. Counting clamp
    hits does not capture this.
47. **The pose and appearance optimisers step every view every iteration.** `p_rot`,
    `p_tr`, `a_gain`, `a_bias` are single `[n_views,3]` tensors, so `.grad` is dense and
    Adam applies its moving average to all rows. Never report pose or appearance
    magnitude without reporting it against view sample count.
48. **`--max_seed 4,000,000` is never mentioned in any plan**, yet chunk 2 at
    `seed_voxel 0.014` produced 3,075,463 seeds — within 25% of the cap. Every R6 chunk
    (two traverses in one 60 m) will hit it and be silently subsampled by `rng(0)`. A
    capacity figure mixing capped and uncapped chunks is uninterpretable. Also
    `voxel_down` keeps the **first** point per voxel via `np.unique`, not the centroid,
    so seed positions carry up to a voxel of quantisation bias.
49. **The iterations ablation is confounded three ways**: optimisation steps, refine
    events (33 -> ~112, since `refine_stop` is a fraction while `refine_every` is
    absolute), and the SH schedule (`sh_every=1200` means degree 2 is active 52% of a 5k
    run and 84% of a 15k run). X4 plus P90 separates them.
50. **R6b is not a controlled view-count experiment either**: `iters` is fixed while views
    double, so each view gets **half** the gradient steps of R5. Either scale `iters` with
    `len(sel)` or publish `grad_steps_per_view` on every R6 figure.
51. **R6 merges two capture runs against a single solved extrinsic and a single K.** If
    that extrinsic was fitted on run2, every run1 view carries its residual as a
    systematic pose error, and an R6 gain would be credited to angular diversity when it
    is calibration transfer. Record calibration provenance per capture run.
52. **R5 changes both iteration count and the artifact fixes relative to R1**, so nothing
    in the full-map comparison is attributable to either alone. R4 is the only
    single-factor run and it is on one chunk. Say so plainly.
53. **Training never clamps renders to [0,1] while evaluation does**, so L1 spends
    gradient on out-of-gamut values that evaluation discards.
54. **Mask reproducibility is asserted, not guaranteed.** The cloud has been rebuilt
    repeatedly, the dog detections are cached model output, and `splat_train.py` will be
    edited before R5. Without a content hash of the cloud, the detection cache and every
    script, the R1-R4 masks cannot be reconstructed and every masked metric for those
    runs is unverifiable.

### 8.6 Statistics

55. **Claiming a difference without an interval.** The ablation PSNRs differ by 0.069 dB.
    The paper's central claim depends on asserting non-significance for one metric and
    significance for another, which is unanswerable without intervals.
56. **Bootstrapping over views treats 0.5 m-spaced views as independent.** Effective
    sample size is tens of blocks, not 2,281 views. The naive bootstrap gives CIs several
    times too narrow — the opposite of what we need. Block bootstrap over 30-60 m blocks,
    and show both widths.
57. **`bootstrap_ci` does not estimate training noise.** It holds the trained model fixed
    and resamples the evaluation set. Run-to-run seed variance is a separate, larger and
    currently unmeasured quantity (X1), and gsplat's atomic backward means even an
    identical rerun diverges.
58. **Every ablation is n=1 chunk** out of 19, on s=120-180 m. Chunk-to-chunk variation
    in coverage and seed density is plausibly as large as the between-run effects (X5).
59. **An unstated smoother is not a measurement.** Single-view batches swing raw L1
    between 0.048 and 0.086 between adjacent iterations. State the EMA half-life, always
    draw the raw trace behind it, and prefer the view-fixed-effect variance decomposition
    (P113) to an EMA of a view-dominated signal.

### 8.7 Instrumentation that breaks the thing it measures

60. **Per-iteration `.item()` is a device sync** and would inflate `step_ms` by double
    digits. Accumulate into preallocated GPU tensors and transfer once per flush.
61. **A probe evaluation inside the training loop can change the training trajectory.**
    Drawing probe renders through the same torch RNG stream shifts every subsequent view
    draw and densification decision, so the instrumented R5 would not be the same
    experiment as R1. Use a dedicated `torch.Generator`, snapshot and restore global RNG
    state around every probe, leave the strategy state dict untouched, and **verify** by
    running 600 iterations with and without probing and checking bit-identical parameters.
62. **Probe evaluations corrupt the runtime measurements** unless flagged. Log
    `eval_start_ns`/`eval_end_ns`, subtract probe time from the training timer, and never
    run LPIPS, DISTS, FLIP, Puzzle Similarity or the semantic segmenter while a training
    job holds the GPU.
63. **The probe set must not leak or drift.** Fix one probe list before R5 launches, hash
    it into the manifest, use the identical list for every run, and keep it disjoint from
    the test split.
64. **"Flush every 500 iterations" contradicts "a restart loses nothing."** Write one line
    per record with line buffering and a monotonic `seq`, have the reader discard a
    trailing partial line, and fsync at phase boundaries rather than per iteration.
65. **`torch.quantile` raises above ~16 M elements** — 4.7 M gaussians x 3 scale axes is
    14.1 M and R6 chunks will be denser. Every logging call wrapped in try/except with a
    failure counter, never re-raised, plus a 50-iteration dry run that exercises every
    path before the 23 h launch.
66. **Clamped histograms hide the tail.** Store explicit underflow and overflow counts, or
    a heatmap shows a bright edge row that readers will read as a mode.
67. **Full-model snapshots are ~250 MB in fp16 at 3.5 M gaussians.** Every 500 iterations
    across 19 chunks at 15k would write ~140 GB and add hours of I/O. Snapshot scalars and
    histograms often, the full model rarely (every 2,500 iterations plus chunk end, and
    log-spaced for one chunk only), and record the write duration so I/O appears in the
    timing figures instead of hiding inside `step_ms`.
68. **One JSON line per iteration x 19 chunks x 15k iterations is 285 k lines** before any
    new field; inline histograms multiply that by an order of magnitude. Arrays go to the
    `.npz` sidecar. A metrics volume that fills at hour 20 is a crash-safety failure
    caused by the crash-safety instrumentation.
69. **Joining on wall clock breaks over 50 h.** An NTP step or a suspend misaligns the
    power trace against the step-time trace and manufactures a throttling story. Log
    `time.monotonic()` in both the trainer and the daemon and join on it.
70. **`nvidia-smi` has no monotonic energy counter.** All energy here is a 1 Hz trapezoid
    over an internally averaged signal that aliases 575 W transients. Publish the sample
    count, gap count, max `dt` and trapezoid-vs-rectangle difference with every kJ figure,
    and never difference the counter at 100 ms granularity.
71. **Nothing measures the cost of the instrumentation.** Measure instrumented versus
    uninstrumented step time on the same chunk and publish the overhead, or the systems
    figures are measuring the measurement.
72. **Plotting 19 chunks on one stitched `iter_global` axis** invites reading it as a
    single optimisation when it is 19 independent models with 19 independent
    initialisations. Chunk boundaries are not restarts. Use per-chunk aligned axes with
    chunk as the series; keep the global axis only for device-continuous quantities.
73. **Chunk-granular resume duplicates records.** A chunk partially trained in session A
    and retrained in session B appears twice; concatenating shows two overlapping growth
    curves and a count that jumps backwards. Apply the dedupe rule of section 2.3.
74. **An untested checkpoint is not a checkpoint.** Run the `kill -9` drill (X6).

---

## 9. Implementation order

**The launch is time-critical.** R5 is ~23 h and R6 is ~80 h behind it, and the
telemetry is only valid if nothing else is on the GPU — so every hour spent building
instrumentation is an hour the GPU sits idle, and every hour the GPU runs uninstrumented
is a figure that cannot be made later. The split below is therefore deliberately brutal:
**P0 is roughly four hours of work and nothing else blocks the launch.**

### P0 — must be done before R5 launches (~4 h)

Ordered by (value / minutes). Items 1-4 are each under 30 minutes.

| order | item | metrics | why it cannot wait |
|---|---|---|---|
| 1 | Write the split file next to `cameras.json`: `test` = every 8th; `block_test` = all views in 2/5/10 m windows every 60 m; `probe` = fixed 24; `probe_holdout` = fixed 8. Hash it into the manifest. Make `sel` exclude `test` and `block_test` | L04 | Free, and retroactively impossible. Without it the paper cannot make a novel-view claim at all |
| 2 | Add `a_gain`, `a_bias` to the `pose_%03d.npz` `savez` | L60 | One line. Without it no post-hoc render reproduces a training-time image, for R5 or ever |
| 3 | Add `t_mono` to the `MetricLogger` envelope and the telemetry record; log `t_wall_minus_mono` hourly | L02 | One line each. Without it the 23 h and 50 h trace joins are hostage to NTP |
| 4 | Add the device/numerics/data-hash/exclusivity/pre-registration blocks to `manifest()`; extend `gpu_telemetry.FIELDS` with `power.draw.instant`, `power.draw.average`, `ecc.errors.uncorrected.volatile.total`, `retired_pages.pending`; probe NVML energy once and record the result | 2.6, 3.1 | A driver update or a `-pl` change between R5 and R6 would silently invalidate every energy comparison, and nothing else would record it |
| 5 | Extend `instrument_strategy()`: `n_prune_by_reason`, `n_selected`, `frac_above_grow_grad2d`, `frac_above_split_boundary`, `split_path_live`, counts before/after, and `grad2d`/`vis_count` snapshots taken **inside** the refine branch before `zero_()` | L22, L24-L28 | The saturation argument and the split-never-fires finding both live here, and the state is zeroed microseconds after it is computable |
| 6 | Extend `distributions()`: opacity logits, quaternion norms, three sorted scale axes, clamp fraction and hits, clamp momentum, explicit under/overflow bins; align `dist_every` to a multiple of `refine_every` | L30-L36, 2.5 | Quaternion norm is unrecoverable and is a crash mode; the rest is a trajectory |
| 7 | Add the per-iteration fields to the existing `iter_push` stack: `app_reg`, `mask_px`, `null_iter`, `depth_sup_frac`, `depth_p50/p90/p99`, `train_psnr`, `oob_frac`, `alpha_in_mask`, `alpha_sky`, `alpha_silhouette`, `step_ms`, `sh_active`, `nnz`, `tiles`, `radius_p50_px`, `frac_subpixel` | L05-L19, L45-L48 | All free at the loss site; `alpha_sky` is the only falsifiable bloom metric and R5's bloom claim depends on it |
| 8 | Probe pass: fixed 24+8 views, every 500 iterations, dedicated RNG generator with global state snapshot/restore, `eval_start_ns`/`eval_end_ns`, time subtracted from the training timer, **uint8 PNGs dumped** to `probe/<chunk>/<iter>/` | L54-L56 | The convergence question ("is 15k enough or still climbing") cannot be answered any other way, and without the PNGs the iteration axis is locked to four scalars forever |
| 9 | Seed render at iteration 0, split by view class | L57 | The zero-point of every convergence curve and the leakage probe |
| 10 | Export-time additions: `n_in_core` and `n_in_core_and_opaque` separately, `frac_below_export_opa_at_end`, and the two-render `export_fidelity_delta` | L59, L61 | Validates every post-hoc number in section 5 |
| 11 | Mid-chunk checkpoint (params + **all 12 Adam moments + step counters** + pose/appearance + their optimiser state + strategy state + RNG + `it`/`chunk`/args), temp-then-rename, two rotating slots, `--resume` to load it | L62 | A chunk is 24 min to >2 h; the stated requirement is that a restart loses nothing |
| 12 | Fail-safe wrapper on every logging call + `instr_fail` counters + `numeric_health` + **a 50-iteration dry run that exercises every path** | L63 | An uncaught exception at hour 19 of 23 destroys the run the instrumentation existed to document |
| 13 | Array sidecar (`arrays_<session>.npz`) and the `*_hist_ref` indirection; log `metrics_mib`/`disk_free_gb` | 2.5, L53 | Prevents the crash-safety instrumentation from filling the disk at hour 20 |
| 14 | `--metrics_dir` and `--run_id` **actually passed** on the R5 command line, and `guard_exclusive` honoured | all | The two runs on the GPU right now were launched without `--metrics_dir`. This is the failure mode to not repeat |
| 15 | Launch R5. Capture a 600 s idle power baseline first | P96 | |

Explicitly **not** in P0, and the reasons: the probe PNG dump is in P0 (item 8) because
pixels on the iteration axis are unrecoverable, but every metric computed *from* those
PNGs is P1. Per-term gradients (L41), full-batch gradients (L42), Adam state (L43),
phase timers (L50) and iteration snapshots (L58) are desirable and cheap, but each is a
trajectory we can live without for one run; if any of them can be added in under ten
minutes, add it, otherwise it waits for R6.

### P1 — build while R5 runs (~23 h of wall clock available, CPU only)

Nothing here may touch the GPU.

1. **The free, zero-GPU measurements, immediately.** `view_angle_spread_deg`,
   `n_views_observing_gaussian` and `observations_per_gaussian` (P74) for run2-only,
   run1+run2 @1.0 m and run1+run2 @0.5 m — this **predicts R6's benefit before we spend
   80 h on it**, and if the curve barely moves the R6b budget should be reconsidered.
   Then `frac_above_split_boundary` (P65) and `clone_twin_fraction` (P64) from
   `chunk_002.npz`, and the whole pose family (P75-P80) from `pose_*.npz`.
2. **The interleaved held-out set** (P81): re-harvest a few hundred of the ~66,000
   discarded camera frames at 0.05-0.25 m from a training view, undistort and mask them
   with the identical pipeline, exclude frames below 0.05 m/s. CPU work. This is the
   cheapest high-value measurement in the project and it converts R1-R4 from
   reconstruction-fidelity-only into runs with a real NVS number.
3. **The analysis library**: JSONL reader with the dedupe rule and partial-line
   tolerance, the array-sidecar reader, the energy integrator with its gap audit and
   four-way bracket, the throttle-fraction reducer, the block bootstrap and the paired
   bootstrap. All pure Python on files already on disk.
4. **Extend `splat_eval.py`** with the metrics it lacks: P15-P22 (common mask, CC
   variants, eroded-map SSIM, MS-SSIM, IW-SSIM, delta-E), P25-P32 (ST-LPIPS, DISTS,
   GMSD, FSIM, PSNR-HVS, NLPD, VIF, FLIP), P37-P42 (DC normalisation, MTF50 in
   cycles/degree, PSF fit, slope, residual spectrum), P45 (incoherent complement),
   P46-P54 (the gradient and edge family, radial profile). Bump `metric_version`.
5. **Cache the content-class segmentation** (P11) — CPU-only model, or wait for the GPU.
   Then `person_pixel_frac`, the `_nodyn` variants and `known_defect_region_id` (P12).
6. **Extend `splat_figs.py`** to the catalogue of section 6, starting with the 50
   cross-run figures, which are where the claims live.
7. **Retrofit R1-R4**: run the extended evaluator over `splat_out/`, `splat_c1/`,
   `splat_c2/` and the capacity/iteration exports at one pinned config, dump uint8
   predictions (P111), write `eval_manifest`, and produce their 10-15 post-hoc per-run
   figures. GPU-dependent, so this part queues behind R5.
8. **Parse the legacy logs** (P102) and publish the instrumentation-coverage matrix
   (figure 3) rather than interpolating over the gaps.

### P2 — between R5 and R6 (~14 GPU-hours of short runs)

In this order, because the first one gates the credibility of everything before it:

1. **X1 seed replicates** (~2 h). Until this exists, the ablation table has no error bar
   and neither "PSNR is flat" nor "+57% sharpness" is a finding.
2. **X6 the `kill -9` drill** (~10 min). Validate the checkpoint before R6's 50 h bets
   on it.
3. **X2 component ablation matrix** (~5-6 h). The only evidence that surfel init, LiDAR
   depth supervision and support masking are worth anything.
4. **X3 stock-gsplat baseline** (a few hours). The only comparison to prior work.
5. **X4 densification-matched control** (~2 h) and **P90** at eval time, to deconfound
   the iterations result.
6. **X5 ablation on two more chunks** (~5 h), if time allows, to stop every ablation
   being n=1.

Then launch R6a, with the R5 instrumentation unchanged except for the R6-specific
additions: per-capture-run calibration provenance (P51 in the pitfalls), `n_seed_capped`
watched closely because merged chunks will hit the 4 M cap, and either `iters` scaled
with `len(sel)` or `grad_steps_per_view` printed on every R6 figure.

### P3 — after R6

`human_2afc_preference` (P114, half a day, zero GPU), `evaluator_calibration_offset`
(P110), the off-path grids (P86), the temporal metrics (P93, P94), and the write-up.

---

### One-paragraph summary for whoever implements this

Fifteen items, roughly four hours, stand between here and a launch that produces every
figure in this document. The three that matter most are all under half an hour: write
the holdout/probe split file, add `a_gain`/`a_bias` to the pose export, and dump probe
PNGs every 500 iterations. Everything else in section 4 is a trajectory we would like;
those three are the difference between a paper and a pile of renders. And before
launching, check that `--metrics_dir` is actually on the command line and that the GPU
is yours alone — the two runs training as this was written satisfy neither.
