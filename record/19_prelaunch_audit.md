# 19 — Pre-launch audit triage (R5 / R6)

Audited 2026-12-09, hours before committing ~2 GPU-days. Six areas reviewed, every
serious finding attacked by an independent skeptic, every surviving finding
re-verified against source and against on-disk artefacts before being listed here.
Nothing in `present/` was modified by this audit: live training jobs hold that
directory, so every item below is a patch to apply, not a patch applied.

---

## 1. VERDICT

**Do not launch R5 as currently scripted. Four fixes first, all cheap, none GPU.**
`experiments/R5_full15k.sh` passes no `--split`, so `splat_train.py` takes its
all-views branch: the 285 interleaved test views and 100 extrapolation-block views
would be trained on, and because the entire probe apparatus is gated on `if split:`
the run would also emit **no quality-vs-iteration curve of any kind** — 23–32 h
producing training metrics only, with no held-out set manufacturable afterwards.
Three smaller defects in the same breath are also unrecoverable post hoc because no
intermediate checkpoints are saved: the train and held-out probe curves are scored
over different pixel populations (so their difference, the one new number both runs
exist to produce, mostly measures the mask difference and grows with training), the
held-out probe averages interpolation and extrapolation views into one mean whose
mix varies 0/8–4/8 by chunk, and ~8–10 % of each chunk's iterations run on views
with an empty support mask and produce no gradient at all. Total edit: one line in
the launch script plus ~20 additive lines in `splat_train.py` / `splat_metrics.py`,
none of which touch the loss, the seeds, the strategy or the export. Editing
`splat_train.py` is safe for the three C-series jobs now running — Python read their
copy at import — but it is the operator's call, not this audit's. **The registration
chain is a separate matter: every reloc2/apply_reloc finding is R6-only. R5 uses
run2 alone and is wholly unaffected by them, so R5 can go as soon as the four items
in §2 are in.** Expect R5 to take ~25–35 h rather than 23–32 h once blocker 4 is
fixed, because iterations that currently no-op will do real work.

---

## 2. LAUNCH BLOCKERS

### B1. R5 never passes `--split` — the run trains on its own test set and logs no probe curves
**File:** `/home/asas_labs/hudson/experiments/R5_full15k.sh` (line 25 is the last
continuation of the invocation).

`splat2/split.json` exists and is sound (written 14:24, `n_views` 2281, train 1896 /
test 285 / block_test 100, sha `83f676ab140a75ee`, positional indices into
`cameras.json['views']` — exactly the index space the trainer tests against).
`R5_full15k.sh` was written at 14:02 and predates it. With `--split` absent,
`splat_train.py:598` leaves `a._split = None`; `train_chunk:158-164` takes
`else: sel, sel_held = sel_all, np.array([])`; and `:359`'s `if split:` suppresses
construction of **both** probe sets, so `_run_probes` returns immediately while
`log.safe('probe', ...)` fires 31 no-op times per chunk. `grep -n -- "--split"` over
`experiments/*.sh` and `record/*.md` returns only the argparse definition.

**Patch** — one line, after line 25 of `R5_full15k.sh`:

```sh
  --split $P/splat2/split.json \
```

Add the same line to `R6a_*.sh` / `R6b_*.sh` when written. Optionally, in the same
pass as B2–B4, make the two incapable of drifting apart again — in `main()`:

```python
    ap.add_argument('--no_split', action='store_true',
                    help='deliberately train on every view: no held-out set, no '
                         'probe curves. Only for ablations compared against A1-A4.')
```
```python
    a._split = None
    if a.split:
        a._split = json.load(open(a.split))
        print(f"  split: train {a._split['counts']['train']}  "
              f"test {a._split['counts']['test']}  "
              f"block {a._split['counts']['block_test']}  "
              f"(sha {a._split.get('sha256_16','?')})", flush=True)
    elif not a.no_split:
        sys.exit('refusing to start: pass --split splat2/split.json '
                 '(sha 83f676ab140a75ee), or --no_split to train on ALL views '
                 'with no held-out set and no probes')
```

and after `V = meta['views']`:

```python
    if a._split and a._split['n_views'] != len(V):
        sys.exit(f"split is for {a._split['n_views']} views, "
                 f"cameras.json has {len(V)}")
```

The `--no_split` escape hatch is mandatory if the guard goes in: the C1–C3 / A1–A4
ablation command lines legitimately want all views for comparability, and a bare
`--split`-required guard would reject them. Do not bother logging the split sha into
the manifest — `a._split` is set before `log.manifest(a)` and the manifest
serialises `vars(args)`, so it is already there.

**Verified safe:** honouring the split leaves 27–157 training views per chunk, all
above `--min_views 12`; `ncore` is computed from all core views so `--min_core 10`
is unaffected and it remains 19 trained chunks; all 385 held-out views have both
`splat2/images/NNNNN.jpg` and `splat2/masks/NNNNN.png`, so the probe-holdout loader
cannot hit its `im is None` path.

**At launch, verify stdout prints** `split: train 1896  test 285  block 100  (sha
83f676ab...)` before chunk 00, that `chunk_start` records in
`runs/R5_full15k/train.jsonl` have `n_views_held > 0`, and that `probe_*` records
appear within the first 500 iterations.

**Consequence of not fixing:** every number R5 produces is a training metric; no
interpolation test set, no extrapolation blocks, no convergence curve; 23–32 h of
GPU, unrecoverable without retraining, and R6 has no sound R5 to be compared
against. `splat_eval.py` never reads the split either, so nothing catches it later.

---

### B2. The two probe curves whose difference is called the over-fitting signal are scored on different pixel sets — and in different colour spaces
**File:** `/home/asas_labs/hudson/present/splat_train.py:127` vs `:388-389`
(and `splat_train.py:123-124` vs `:131-132`).

Train side gets the full four-term training mask, `keepm = (mk > 127) & (sup > 0) &
~skyband & ~bad` (`:313`), passed at `:127`. Held-out side gets only the dynamic
mask, `(mkh > 127)` (`:389`). Both enter `splat_metrics.py:295` as `valid = valid & m`.
Measured in the one probe run on disk (`runs/_probetest/train.jsonl`): coverage
0.3415 train vs 0.4997 holdout at the same iteration — the held-out metric scores
~46 % more pixels, 31.7 % of them ones the train side deliberately excludes, drawn
from unsupervised sky / river / silhouette-fringe regions that carry no gradient.
Because those pixels barely improve while supervised pixels do, the bias **grows
with training**: the logged gap runs 0.013 → 0.355 → 0.520 dB over 400 iterations,
which is exactly the shape `splat_figs.py:315-328` draws as "generalisation gap vs
iteration". Independent bound on the magnitude: splitting the holdout region by
local-Laplacian energy puts the flat (sky/water-like) regions at 2.9–10.5× the MSE
of textured regions in 7 of 8 views, i.e. 1–3 dB of spurious deficit against a
target signal of a few tenths of a dB. Compounding it, the train probe renders
through the **refined pose and the fitted per-image exposure** (`:123-124`) while
the holdout probe gets raw `E` and no gain/bias (`:131-132`); a free per-channel
affine is worth +1.0 to +1.8 dB on these very images, and `a_gain/a_bias` were
identically zero in the smoke run only because `pose_warmup=800 > iters=400`. At
15,000 iterations they will not be.

`splat_metrics.py:326-332` persists scalar aggregates only — no per-pixel error, no
alpha map, and `probe_png` dumps RGB without alpha — so this cannot be repaired
after the run.

**Patch** — purely additive; adds one mask-matched *and* convention-matched train
series beside the existing one, and touches neither `msks`, the loss, nor any
training path. In `splat_train.py`:

1. at the `gts, msks, deps = [], [], []` initialisation (~`:252`), add `pmsks = []`;
2. beside `msks.append(...)` (~`:313`), add
   `pmsks.append(torch.from_numpy((mk > 127).astype(np.uint8)))`;
3. pass `pmsks` into `_run_probes`, and after the existing `probe.run('train', ...)`
   call add a second series that matches the holdout convention in mask, pose and
   exposure:

```python
    if tr:
        def rend_pm(k):                      # raw pose, no gain/bias: holdout convention
            return _probe_render(params, vm0[k:k + 1], Kt, W, H, shd, a.far)
        probe.run('trainpm', ci, it, tr, rend_pm,
                  lambda k: gts[k].float().div(255).permute(1, 2, 0).numpy(),
                  lambda k: pmsks[k].cpu().numpy().astype(bool))
```

4. in `splat_figs.py`, add `'trainpm'` to the tag tuples at `:298` and `:335`, and
   build the gap figure at `:315` from `probe_trainpm` instead of `probe_train`.

`probe_trainpm.psnr - probe_holdout.psnr` is then like-for-like on all three axes
that were mismatched. Built-in check that the fix took: `probe_trainpm.coverage`
should land within noise of `probe_holdout.coverage`. Cost is one extra 8-view
render per probe interval; probe time is already measured and subtracted at
`splat_metrics.py:332`.

**Do not** take either tempting shortcut. Changing `:127` to the raw person mask
destroys `probe_train`'s `alpha_outside_support`, which is the only working bloom
metric. And do **not** refactor `:266-314` into a `support_mask(view)` helper to give
the holdout views a LiDAR-backed mask: that block builds the mask that feeds the
loss, and rewriting it hours before a 2-day run risks far more than it buys over
the additive version. One line of hygiene while in `splat_figs.py`: drop the
`holdout` series from the `alpha_outside_support` figure (`:335`), because for
held-out views `~m` is the pedestrian cut-outs, not "outside support" — the two
series on that axis are not the same quantity.

**Consequence of not fixing:** the only in-training over-fitting measurement either
run produces is a mixture of over-fitting, mask definition, exposure fitting and
pose refinement, with an iteration-dependent bias of the same sign and larger
magnitude than the effect sought. A converging model reads as over-fitting, and the
curve cannot be recomputed without retraining. (The post-hoc end-point comparison in
`splat_eval.py:160-170` masks every view uniformly and does survive, so what is lost
is specifically the iteration dependence.)

---

### B3. ~8–10 % of every chunk's iterations train on an empty support mask and are logged as `l1 = 0`
**File:** `/home/asas_labs/hudson/present/splat_train.py:153` vs `:179`, consumed at
`:401` / `:405`.

The view window uses the full overlap (`±a.overlap`, 15 m, `:153`); the seed window
uses half of it (`±a.overlap*0.5`, 7.5 m, `:179`). The per-view LiDAR depth buffer is
rasterised from those seeds only (`:255-277`), so a camera at the leading edge looks
forward into unseeded space: `dvalid` is empty, `sup` is 0 everywhere,
`nosup → big → skyband` covers the frame, and `keepm` is empty. `nval` then clamps to
1 (`:424`) and `l1`, `dssim` and `depth` are all exactly 0. Because
`lss = 1 - ssim(rgbp*m3, gt*m3)` multiplies by the mask *before* SSIM, the gradient
w.r.t. every parameter is identically zero — the iteration contributes nothing.

Measured, not hypothesised: `runs/C3_iter_capacity/train.jsonl` has 173 of 1670 iter
records (10.4 %) at `l1 == 0.0`, from exactly 19 contiguous views (375–393, arc
185.65–194.64 m) against a seed window ending at 187.5 m for that chunk; no other
view ever logs a zero. Replaying the real 19-chunk edge layout: 271/3362 view-slots
(8.1 %) strictly past the seed window, 342/3362 (10.2 %) counting the ~1.85 m
visibility margin. Chunk 18 (`c1 = inf`) is immune. So chunks 0–17 get ~13,440
effective supervising steps instead of 15,000.

**Patch** — replace the `cov` line at `:317`:

```python
    live = [i for i in range(len(sel)) if int(msks[i].sum()) > 0]
    if not live:
        print(f'  chunk {ci:02d}  no view has LiDAR support -- skipped', flush=True)
        return None
    cov = float(np.mean([msks[i].float().mean().item() for i in live]))
```

then draw the sampling order from `live` at `:401` and `:405`:

```python
    order = np.asarray(live)[np.random.default_rng(ci).permutation(len(live))]
    ...
            order = np.asarray(live)[np.random.default_rng(ci + it).permutation(len(live))]
```

and add `n_views_live=int(len(live))` to the `chunk_start` record, with
`epochs_per_chunk` / `grad_steps_per_view` dividing by `max(len(live), 1)` instead of
`len(sel)`. Do **not** re-index `sel`: `i` stays a `sel`-local index, so `sel[i]`
logging, `vm0`, `p_rot`/`p_tr`, `a_gain`/`a_bias` and the `pose_*.npz` export are all
untouched. Do **not** take the alternative of widening the seed window at `:179` to
`a.overlap` — that changes seed counts, surfel k-NN neighbourhoods and densification
*inside the exported core*, not just the dead edge.

**Two consequences to accept, not bugs.** R5 runs ~8–10 % longer than the 23–32 h
estimate, because every iteration now does real work (the dead ones are cheap: median
73 ms vs 1719 ms live, so only ~0.5–2 % of wall time is currently wasted — this fix
buys correctness, not speed). And the sampling RNG stream changes, so R5/R6 loss
curves are no longer iteration-for-iteration comparable with the C3 ablations.

**Consequence of not fixing:** the headline intervention of R5 is 15,000 iterations
(the ablation's only real lever: hi-freq coherence 0.168 → 0.264 vs 5k). Unfixed,
17 of 19 chunks receive ~13,440. The logged `support` figure is also ~10 % low
(0.603 against a true live ~0.673) and `epochs_per_chunk` is overstated by the same
factor. Note the loss *figures* are fine — `splat_figs.py:88` already filters
`r[key] > 0`.

---

### B4. The held-out probe averages interpolation and extrapolation views into one mean, and logs only the mean
**File:** `/home/asas_labs/hudson/present/splat_train.py:160-162` and `:374`;
`/home/asas_labs/hudson/present/splat_metrics.py:326-332`.

`sel_held` is one set, `test | block_test`, and `:374` samples the probe from the
union. `make_split.py:13-20` is explicit that these measure different things: `test`
views sit 0.5 m from two training views (interpolation); `block_test` views sit
inside 2 m, 5 m and 10 m holes (extrapolation, up to 5 m from the nearest training
view). `Probe.run` then reports aggregates only; the per-view lists `ps`, `cov`,
`b1`, `b2`, `alpha_out` are discarded and the record does not say which views were
sampled. Simulating the real configuration (11 blocks at 128.5–1013.5 m, 19 chunks),
extrapolation views per chunk's 8 holdout probes run **0, 1, 1, 3, 2, 4, 1, 1, 3, 3,
0, 2, 2, 2, 3, 1, 3, 2, 0** — a mix varying 0/8 to 4/8, with 10 m-hole views in
chunks 4, 5, 9, 13, 14 and none in 0, 10, 18. Note `make_split.py:93` already builds
`split['probe_holdout']` from `test` only, deliberately excluding `block_test`, and
`splat_train.py` never reads that key.

**Patch** — around `:374`, partition instead of sampling the union:

```python
    tset, bset = set(split['test']), set(split['block_test'])
    h_t = [int(i) for i in sel_held if int(i) in tset]
    h_b = [int(i) for i in sel_held if int(i) in bset]
    groups = {'holdout': [h_t[k] for k in _even(len(h_t), a.probe_n)],
              'block':   [h_b[k] for k in _even(len(h_b), a.probe_n)]}
```

run the existing per-view image-loading loop (`:376-390`) once per group into
`probe_sets[name]`, and in `_run_probes` wrap the holdout branch in
`for tag in ('holdout', 'block'):` with `ho = probe_sets.get(tag, [])` and
`probe.run(tag, ...)` — `Probe.run` already takes the tag. Keeping the name
`holdout` for the test-only set means `splat_figs.py` / `splat_compare.py` keep
working unchanged and the existing holdout and gap figures become comparable chunk
to chunk; `probe_block` records are logged and silently unplotted until `'block'` is
added to the tag tuple at `splat_figs.py:297`.

Independently, make the irreplaceable data auditable — in `splat_metrics.py`, add to
the `rec` dict at `:326-332`:

```python
                   view_ids=[...], psnr_each=[round(x, 3) for x in ps],
```

collecting the ids **inside** the scoring loop alongside `ps`, not from `views`,
because the `continue` branches (`ren is None`, `valid.sum() < 5000`) skip views.

Do **not** simply drop `block_test` from the probe set: that removes the only
vs-iteration signal for extrapolation across a hole, which `make_split.py:16-20`
calls the only test that can expose the single-pass parallax problem.

**Consequence of not fixing:** the holdout curve and the generalisation-gap figure
carry a per-chunk offset of unknown size that has nothing to do with the model; a
chunk containing a 10 m block looks catastrophically worse for a reason that is pure
sampling. Partly recoverable (`probe_png` names every dumped view, so ids and
approximate per-view PSNR can be reconstructed), but the exact `valid` sets cannot be,
and the within-chunk shape — "did 15k iterations need 15k?" — is the one part that
survives unaided.

---

## 3. FIX BEFORE R6 (but not before R5)

R5 is run2-only. Nothing below touches it. All of it is CPU work.

**R1. `reloc2.py` solves and bounds in a world-origin gauge, so neither the 2.5 m cap
nor the anisotropic prior does what it says.** `:124-135` builds
`J = hstack([cross(p, nq), nq])` from absolute LIO-SAM map coordinates, and
`T = dT @ T` (`:173`) accumulates there. run1's track runs 5.86 m → 1015.46 m from
that origin. Four measured consequences. (a) `shift_m = norm(T[:3,3])` (`:291`) and
`jump` (`:282`) are the translation *column*, not the displacement `(R-I)p + t` that
is actually applied: on the 103 windows of `run1_reloc_BAD.npz` the ratio of true
window-centre displacement to logged shift spans **0.353–1.456**, 14 windows move
further than logged (worst: 8.98 m physical reported as 6.17 m), and 17 windows have
their logged shift more than double the physical one — so a 2.5 m cap bounds the
physical correction at ~3.6 m, and for a pure origin-rotation solution it bounds
nothing at all. The famous "23 m" was itself mis-measured: `|t| = 23.3 m` at s=1000
against 8.59 m of physical displacement, with 18.0 m of lever-arm term. (b) The prior
is gauge-diluted by a measured **1.1×–1,780×** depending on window, and the dilution
is worst exactly where the path bends off the radius vector (s=780, s=900) — the
`BAD` run's excursions land in the diluted directions (lateral −10 to −13 m, vertical
−7.6 m) while along-track stayed 3.5–6.8 m, i.e. the prior steered into the cheap
route. (c) The gauge manufactures a near-null in `H`: on a synthetic 40 m corridor
window at a 500 m lever, smallest eigenvalue 10.6 origin-referred vs 400.0
window-centred, `cond` 4.7e8 vs 6.6e3; the live log's `cond` climbing 3.3e4 → 6.4e8
over a geometrically uniform corridor is this artifact tracking `|c|²`, not geometry.
(d) Consequently the flagship degeneracy diagnostic lies in the most damaging possible
direction: `worst_dir_along` reads **0.000 on the same synthetic data that reads 1.000
window-centred**, and the live run reports 0.000–0.271 across every window — i.e. it
says along-track is well constrained, on a 1 km straight corridor, which is the exact
opposite of the known geometry. There is also no rotation guard anywhere and no angle
field in the log, while the `BAD` run reached 6.35°.

Fix, ~10 lines, `c` already in scope at `:257` (pass it as `c_win`):

```python
# :135 and :184
    J = np.hstack([np.cross(p - c_win, nq), nq])
# :172-173 -- compose about c_win, T stays a world-frame 4x4
    Rd = so3_exp(xi[:3])
    dT = np.eye(4); dT[:3, :3] = Rd; dT[:3, 3] = xi[3:] + c_win - Rd @ c_win
    T = dT @ T
# :160 -- prior in the same centred gauge
    dt = (T[:3, :3] @ c_win + T[:3, 3]) - (T_anchor[:3, :3] @ c_win + T_anchor[:3, 3])
# :282 / :291 -- cap and continuity on the real quantity
    disp = lambda M: M[:3, :3] @ c + M[:3, 3] - c
    shift_m = float(np.linalg.norm(disp(T)))
    jump    = float(np.linalg.norm(disp(T) - disp(Tprev)))
```

plus the rotation guard the cap cannot see:
`ang = degrees(arccos(clip((trace(T[:3,:3])-1)/2,-1,1)))`, add `and ang < a.max_rot`
to `good` with `--max_rot` default 0.3, and log `ang` in the JSONL. Skip
non-dimensionalising the rotation columns by a window radius `L`: the centred gauge
already brings `cond` to ~6.6e3, and dividing by `L` silently changes the meaning of
`lam_rot` — measured, it also flips `worst_dir_along` from 1.000 to 0.004 at L=20 m,
making `L` a knob that decides the answer. **Expect and accept two consequences:**
`lam_along`/`lam_lat`/`lam_rot` now mean what the docstring says, so the current
values are far stiffer in real terms and must be re-tuned; and `worst_dir_along`
should now read near 1.0 — that is the sanity check that the fix took. This subsumes
the separate diagnostic finding (origin-referred `H`, unweighted `J'J` rather than the
Huber- and `w_dir`-weighted matrix actually solved). **Until it is fixed, do not cite
the `along` column as evidence the corridor degeneracy is gone.**

**R2. The rejection gate is a stuck controller.** `jump` is measured against `Tprev`
(`:282`), and `Tprev` updates only on acceptance (`:296`); on rejection `T = Tprev`
(`:298`) and `Tpred = Tprev` (`:275`) re-seed from the stale value. The comment at
`:283-287` documents this exact bug being fixed for window 0 and never generalised.
Live: `rmse_p2pl` a healthy 0.043–0.061 throughout, yet `jump` plateaus at ~1.2 m
(not growing linearly, which is the proof that consecutive *solved* transforms are
nearly identical and only the reference is stale), and **5 of 103 windows accepted —
all at s ≤ 110 m**. Fix: keep a separate reference that updates unconditionally.
After `Tprev = T0.copy()` add `Tsolv = T0.copy()`, and replace `:282` with

```python
    jump = float(np.linalg.norm(T[:3, 3] - Tsolv[:3, 3]))   # or disp(T) - disp(Tsolv) with R1
    Tsolv = T.copy()          # reference updates UNCONDITIONALLY
```

and add `shift_solved=shift_m` to the record, because today's logged `shift` is the
post-overwrite held value and hides which gate fired. Keep the step gate — `max_shift`
bounds the absolute correction but not a one-window discontinuity inside it.

**R3. `apply_reloc.py` silently holds the endpoint correction over uncovered arc.**
`T_at:41` clips `s` into `[cs[0], cs[-1]]` and `np.interp` clamps too, so with the
current accepted set every run1 camera from s=110 m to s=1019 m — ~89 % of the run —
receives the s=110 window's transform verbatim, rotation included, at levers up to
1015 m. The docstring promises interior bridging only; nothing documents or justifies
holding outside the range, and `build_field` asserts nothing beyond `ok.sum() >= 2`.
Fix in `main()`, **not** in `build_field` (`verify_reloc.py` imports `build_field`
and must still be able to measure a partial field — that is how you learn whether
holding is harmful), immediately after `s_cam` is computed:

```python
    gapmax = float(np.diff(cs).max()) if len(cs) > 1 else np.inf
    if cs[0] > s_cam[0] + 15.0 or cs[-1] < s_cam[-1] - 15.0 or gapmax > 30.0:
        sys.exit(f'field covers {cs[0]:.0f}..{cs[-1]:.0f} m of {s_cam[-1]:.0f} m, '
                 f'largest gap {gapmax:.0f} m -- T_at would hold the endpoint '
                 f'transform over the rest; refusing')
```

Write the check against `s_cam`, not `d['s_pose']`: `apply_reloc` derives arc length
from camera centres while `reloc2` derives it from the LIO-SAM pose track, and the
two parameterisations differ by up to ~1.9 m. Skip the taper-to-identity half of the
proposal — with the hard-fail in, it is unreachable, and it would introduce a seam in
a field whose stated purpose is smoothness. One-word honesty fix while there:
`apply_reloc.py:35` prints origin-referred `norm(trs)` as "correction magnitude";
relabel it (the physically correct number is already printed at `:88`).

**R4. `verify_reloc.py` must PASS before `apply_reloc` feeds R6.** It is the
all-points, no-planarity-filter, no-threshold, per-arc-length median-NN + F-score
gate with a hard `sys.exit(1)` — zero `worse` windows and 30 % improvement required,
sampled every 60 m across the full 1019 m. It is the check that caught Failure 2. No
script chains it to `apply_reloc`; it is a manual step. Make it a step in the R6
runner, not a habit.

**R5. Chunking for a merged view list.** `splat_train.py:621` uses
`s_cam = path_arclen(cs)` — cumulative distance between consecutive cameras in *list
order* — and never reads `v['s']`. Measured on a concatenated list: 2174.24 m → 37
chunks, each containing views from one traverse only (R6's entire hypothesis,
angular diversity within a chunk, becomes zero) and ~45 h instead of 30. Worse, the
traverses run in opposite directions: projecting run1's centres onto run2's track
gives reference s = 1140.3 m at run1's first view and 141.2 m at its last, so
`v['s']` is *reversed* relative to the reference frame — which rules out trusting
`v['s']` and leaves projection onto one reference centreline as the only correct
parameterisation. Fix additively: `--ref_dir` (default `''`, single-run path
byte-identical); when set, `s_cam = project_to_path(cs, cs_ref, s_ref)[0]`, and pass
`cs_ref`/`s_ref` — not the merged arrays — into both the `:640` cloud projection and
the `:498` export-core test so R5's and R6's chunk cores coincide. Set
`total = float(s_ref[-1])`, not `s_cam[-1]`: on a merged list the last entry's
projected s is arbitrary.

**R6. Held-out set leakage under merged runs.** `make_split.py:62-72` already masks
geometrically on `s` (the centres reproduce exactly: 128.5, 217.0, … 1013.5), so the
mechanism is not index exclusion — it is that `apply_reloc.py` writes run1's *own*
arc length into `v['s']`, which is anti-correlated with run2's. On a merged
`cameras.json` each of the 11 holes would be both 100 % filled by the other traverse
*and* mirrored into a second unintended hole ~885 m away. Measured geometry: median
horizontal track separation 3.01 m, optical-axis dot median −0.957 (163.2°) — same
surfaces, anti-parallel. Fix: (a) in the merge step set run1's `s` by projecting onto
run2's camera polyline (`project_to_path`, `splat_train.py:48`) and tag
`v['run']`; (b) split the block mask into exclude-vs-evaluate with the guard band
applied to run1 only, so run2's training set and held-out *images* stay byte-identical
to R5's:

```python
    g = 5.0
    m_excl  = (s >= c-w/2 - g) & (s < c+w/2 + g) & (run == 'run1')
    m_excl |= (s >= c-w/2)     & (s < c+w/2)     & (run == 'run2')
    m_eval  = (s >= c-w/2)     & (s < c+w/2)     & (run == 'run2')
```

(c) hardcode the 11 block centres from R5's `split.json` rather than re-deriving them
from `linspace(s[0]+40, s[-1]-40, 13)[1:-1]`, or the merged run's different `s` range
moves the blocks and R5-vs-R6 `block_test` is incomparable even after the leakage is
fixed. Do **not** guard-band the interleaved `test` set: at 1.0 m spacing with ±2 m it
removes ~50 % of run1 and defeats R6's purpose. Label it "interpolation with
cross-traverse neighbours present" — that is the deployment regime — and make
`block_test` the strict number.

**R7. R6a is not a clean control.** Holding total views at ~2,281 by resampling both
runs to 1.0 m adds run1 *and* halves run2's own sampling (2,284 → 1,142) in one step,
and shifts nearest-same-run training distance from 0.5 m to 1.0 m. Neither sign of
R6a-vs-R5 is attributable. Cheapest close: one short arm, run2-only at 1.0 m, chunk 2,
15k, identical clamps and evaluator (~1.2 h), plus the matching chunk-2 R6a point
(~1.2 h) — that gives the three-way anchor run2@0.5 / run2@1.0 / merged@1.0 on
identical views. Free today: extend the angular-diversity prediction (P74 / figure 66)
from three configs to four by adding run2@1.0 m. If the arm is never run, state the
confound in every R6a caption.

---

## 4. POST-LAUNCH (fix while R5 trains)

All post-hoc; none affects a trained output, none costs GPU training, all regenerate
from artefacts the runs already save.

1. **`splat_eval.py` renders from poses the model was never fitted under** — it never
   opens `pose_*.npz`, which `splat_train.py:518-521` saves for exactly this purpose.
   Measured over 3,362 views: `|rotvec|` mean 0.00128 rad, `|tr|` mean 4.33 mm →
   median reprojection offset 0.73–1.10 px depending on model. Measured band
   decorrelation on the real photographs: b1 ρ falls to 0.797 at 1.0 px. De-biasing
   turns the A1-vs-A3 b1 ρ *tie* (0.3085 vs 0.3097) into a ~14 % advantage and the coh
   gap from 1.23× to ~1.6×, i.e. the 15k verdict strengthens. Add an optional
   `--poses <dir>` (default off so existing numbers reproduce bit-for-bit); carry the
   original list index through the `V` filter at `:124` (`pose_*.npz`'s `views` field
   holds indices into list order, not `v['i']`); guard `a_gain`/`a_bias` with
   `in z.files` (the delivered map's pose files hold only `views/rot/tr`); resolve
   overlap duplicates by which chunk's exported core contains the view; write a
   per-view `pose_refined` flag and aggregate refined and unrefined separately. Then
   re-run A1 and A3 over s=[120,180) both ways. Note the overlap third of full-map
   views carries two different deltas, so its de-bias is approximate.
2. **SSIM and LPIPS are computed over a rectangular crop that is 26–55 % invalid**
   (`:180-191`): the bbox of a non-rectangular mask, where the render is black and the
   photo is bright sky. Measured: SSIM understated by 0.08–0.16 absolute (up to 2.1×);
   19–55 % of each LPIPS score comes from excluded pixels, and the share tracks
   coverage (LPIPS-vs-coverage r = −0.95 in all four ablations, slope −0.59/unit).
   PSNR's coverage slope is negative while SSIM's is positive, so a coverage
   difference moves them in opposite directions. Fix: `ssim_fn(..., full=True)` then
   average the map over the mask eroded by the 7×7 window radius; for LPIPS composite
   the photo into invalid pixels of both images (use `rc.copy()` — `rc` is a view into
   `ren` and the band stats at `:193-196` run afterwards). Then recompute A1–A4 and the
   delivered map. **Until then, stop quoting the absolute SSIM 0.3558 and LPIPS
   0.5875.** The ablation *ordering* survives (coverage spread across A1–A4 is only
   0.013, worth ≤0.008 LPIPS against observed deltas up to 0.056). PSNR 19.48 dB is
   unaffected. For the R6 A-vs-B comparison also pass `--common_mask_dir`, which every
   stored summary shows was never used.
3. **`radial_spectrum` analyses the left square of the bbox, invalid pixels included.**
   `L = L[:h,:h]` with `h = min(L.shape)` keeps the leftmost 720 of ≥720 columns
   (provable from the data: all nine summaries have exactly 510 radial bins, which
   only occurs for h=720) and the square is guaranteed not all-valid at 65 % coverage.
   `A1_baseline` carries a **3.73× power excess at radial bin 1** that is ~identical
   across all eight runs while the models differ a lot — the signature of a geometric
   artifact, not model content. A controlled CPU experiment with a known-true ratio of
   [1.00, 0.72, 0.31, 0.19, 0.19] reports [2.38, 0.86, 1.08, 2.28, 7.31] through this
   code path, so mid and high bands are inflated too by the render/black step edge.
   Fix by apodising both images with the mask (so the invalid region contributes zero
   identically to render and photo), passing `m` into the function, and recording
   `rec['spec_side'] = h`. Prefer mask-weighting over a largest-all-valid square: the
   valid square's side varies per view and `:206-207` pools spectra by bin index, so a
   variable side would silently mis-register the frequency axis. **Mark the published
   1.156 / 0.724 / 0.431 / 0.234 / 0.195 series superseded**, and replace record/16's
   lesson that the >1 low-frequency ratio is "a global gain unrelated to sharpness" —
   that explanation is wrong; this is the cause. The derived layer planned on top of
   this curve (rapsd bands, dc-norm, mtf50, effective GSD, psf_sigma) must wait: a
   Gaussian PSF fitted through a 3.7× coarse-scale artifact yields a quotable but wrong
   "detail finer than N cm is gone".
4. **Spectrum x axis is mislabelled by 1.41×.** `k = arange(len(R))/len(R)` puts
   Nyquist at 0.706 and plots out to 1.41× Nyquist; bin occupancy collapses from 2206
   at r=360 to 20 at r=505, and the right-hand 29 % of every spectrum figure is
   diagonal-corner-only (legitimate unaliased content for a square lattice, but
   anisotropic and sparse). Plotter-side only: `k = arange(len(R))/(sqrt(2)*(len(R)-1))`
   in `splat_figs.py:487` and `splat_compare.py:166`, relabel "spatial frequency
   (cycles/pixel)", add `axvline(0.5)`. Do **not** truncate inside `splat_eval.py`:
   `splat_compare` normalises each run by its own array length, so 361-long R5 arrays
   against 510-long ablation arrays would plot 1.41× apart on one axis. The artifact is
   conservative (ratio 0.108 at true Nyquist vs 0.162 at the corner), so truncating
   strengthens the blur conclusion.
5. **Eleven per-run figures go silently wrong at 19 chunks.** `it` is the within-chunk
   iteration, and seven blocks never split by chunk (`:146-171`, `:174-221`, `:224-233`,
   `:236-247`, `:332-344`, `:345-356`), so x cycles 0→14999 nineteen times:
   `densification_cumulative` draws its cumsum backwards across the axis 19 times, the
   three `heat_*` figures pass an `extent` that is a fabrication, and
   `densification_events` stacks 19 bar sets at identical x. `_gi` was built at `:84`
   for exactly this and is never read. Fix inside `training_figs()` by stamping a
   global step on **all** chunk-tagged records (`_gi` today exists only on `iter`
   records, so a bare substitution would `KeyError`):

   ```python
       cidx = {c: i for i, c in enumerate(chunks)}
       stride = max(r['it'] for r in it) + 1
       for r in recs:
           if 'it' in r and 'chunk' in r:
               r['_gi'] = cidx.get(r['chunk'], 0) * stride + r['it']
   ```

   then substitute `r['_gi']` in those blocks and relabel the axes "global step
   (chunk-major)". Using `stride = iters` rather than 1e6 keeps the heatmap `extent`
   truthful. Fully recoverable: `chunk` is on every record, so the figures regenerate
   from the unchanged log.
6. **`record/18_ablations.md` disagrees with every number the figures print.** The
   models are identical (gaussian counts, needle and faint fractions match to the
   digit); only the image-metric pass differs, because the write-up predates the pinned
   evaluator. Authoritative: PSNR 20.533 / 20.613 / 20.500 / 20.560 and LPIPS 0.5875 /
   0.5636 / 0.5312 / 0.5870. "The same 30 views" is wrong — every summary says
   `stride: 3`, `n_views_eval: 40`. "PSNR is flat (+0.003 dB)" should read −0.034 dB
   paired over the 40 shared views (sem 0.067, t = −0.50), i.e. flat under either
   evaluator; every conclusion of §2 survives, and the top-quintile spectrum ratio
   actually rises more than claimed. Edit the write-up only — no re-eval needed, the
   recompute already ran. Footnote or delete the "hi-freq ratio" column, which has no
   counterpart in any summary. Add a `metric_version` field when the evaluator is next
   touched; its absence is what let two evaluators' numbers coexist.
7. **`splat_compare.py` promises arc-length annotation on every figure and delivers it
   on none.** `s0`/`s1` are written into every summary and never read; `names` is bare
   run ids. A 60 m chunk and the 1.14 km map will sit as adjacent bars with nothing to
   say so. Derive the window from the observed `s` range in `views.jsonl` (already
   loaded at `:48`), not from `s0`/`s1`, whose defaults are ±1e9 — R5 will be evaluated
   without `--s0/--s1` and would otherwise be labelled
   "−1000000000-1000000000 m". Add an `arc window` column to the table. Do **not** add
   the proposed hard refusal on differing windows: R6's two variants legitimately
   differ in extent.
8. **`coherent_ratio` is algebraically `beta²`**, the squared slope of regressing the
   render band on the photo band — verified identical to 4e-6 over eight cases. It is
   unbounded above (4.00 at double contrast, so "share" is the wrong word) and exactly
   invariant to added uncorrelated energy, so needles cannot inflate it *or* deflate
   it. The docstring's "share of the photograph's band energy reproduced in the right
   place" and `splat_compare.py:104`'s "the metric that is not fooled by needles"
   oversell it. Text-only relabel: it is the per-band **signal transfer factor**
   (MTF-analogue); read it with ρ (and ρ² = magnitude-squared coherence, bounded [0,1])
   and with `frac_needle_50`. Do not change the formula — it would break comparability
   with the four summaries on disk — and do not edit `splat_metrics.py` while training
   is live. No decision was distorted: A3 ranks first by coh *and* by ρ in all four
   bands, and ρ sits in the column immediately beside coh in the same table row.

---

## 5. CORRECTNESS CONFIRMED

Checked, attacked, found sound. Do not re-audit.

**Registration solver (the parts that are right).**
- The 0.50 m figure in `thr_list` is a **per-iteration correspondence gate, not a
  convergence basin**. It sits inside `for thr in thr_list: for _ in range(iters)`
  (3 rungs × 25), the step is clipped to ±0.5 m per iteration, and `T` accumulates.
  Truncated-gate ICP walks in: seeded from identity the live job converges to
  0.606–1.095 m, more than 2× the supposed hard limit. Widening the coarsest rung to
  3.0 m, as proposed, is the exact mechanism of documented Failure 1.
- `frac_inlier` of 0.12–0.32 is **near-saturated, not a 80–90 % failure to match**:
  the windows are grossly asymmetric (`nB/nA` = 0.245–0.309, because run2 is the
  cleaned/persistence-filtered cloud), so perfect alignment could not exceed ~0.27.
  It is also computed at the finest 0.12 m rung, not 0.50 m.
- `rmse_p2pl < max_rmse` **is** a tautology (both are 0.12 by construction, and the
  live range 0.0432–0.0613 never decided an outcome) — but it is inert, not dangerous,
  because slide protection comes from `max_shift` plus the identity-anchored prior, and
  the genuinely independent all-points check exists as its own file,
  `verify_reloc.py`. Tightening `--max_rmse` to 0.06 would reject windows for being in
  a sparse stretch (four windows already log 0.0605–0.0613, tracking falling
  `frac_inlier`, i.e. harder geometry rather than a worse transform) and would silently
  bridge long spans from distant anchors — a worse failure than the inert clause.
- `lam_along` is **not** operating as a hard constraint in the configuration actually
  running: the live job uses `--lam_along 1e5` against a measured
  `e1'H_tt e1 = 1.08e5` (κ≈1), and a replay on the real window geometry recovers
  91.3 % of a 0.9 m along-track error and introduces 0.000 m of spurious slide at zero
  error. The 3e6 file default is not the launch path. (The three `lam` values are
  nonetheless uncalibrated absolutes whose meaning changes with point count, voxel
  size and `|p|` — see §6.)
- The **planarity filter does not remove the along-track-informative geometry**. At
  k=16 on a 0.06 m voxel grid the patch radius is ~0.12–0.15 m, so lamp posts (median
  plan 0.53), tree trunks (0.66) and larger poles (0.69) pass against 0.70 for a flat
  wall; only ≤0.04 m railing uprights fail, and for those the smallest-eigenvector
  normal is arbitrary anyway. The retained pole points have near-horizontal normals and
  are deliberately up-weighted 9× by `w = w * (1 + w_dir*|nq·e1|)`. Re-admitting the
  non-planar 11.5 % would pull the solve toward vegetation, pedestrians and
  mixed-pixel returns that moved in the 4 hours between traverses.
- **`verify_reloc.py`'s gate is sound and errs safe.** Line 84 is a single *global*
  test (across-window median NN must drop ≥30 %, and not one window may get even
  marginally worse), not a per-window vote. Measured sensitivity: a ±2 m slide moves
  the along-track median by ~2 %, and the best any 2 m lateral slide can buy is ~11 %
  — nowhere near the 0.700 threshold, so a slide-only field correctly **fails**. Its
  realistic failure mode is a false FAIL on a good field. The proposed replacement
  (|mean signed distance| ≤ 1 cm in every normal bin) would reject essentially any
  real field, and its key premise is backwards: a slide projects onto ground and
  railing normals as ~0, so it registers only in the |n·e_path|≈1 bin, which is
  exactly the bin a straight esplanade lacks.
- **"No rigid shift within ±2 m works, so the ~1 m premise is unsupported" does not
  follow.** The measurements reproduce (median NN 61.8 cm at identity, bottoming at
  47.6 cm over a ±2 m grid), but stratifying run1's points by distance to run2's pose
  track shows 21.7 % at 5–10 m (median NN 143.9 cm) and 2.0 % at 10–20 m (456.3 cm) —
  roughly a quarter of run1 sits metres from anything run2 ever saw, which no rigid
  transform can fix and which produces most of the >2 m tail. The proposed go/no-go
  metric is worse than the problem: the grid search's argmax lands on the grid
  *boundary* at both windows, i.e. it is optimised by sliding run1 laterally into the
  denser part of run2's cloud — the same blindness as Failures 1 and 2.
- **`apply_reloc.py:77` overwriting `v['s']` with chord arc length is correct**, not a
  bug. `splat_train.py:621` uses the identical chord-sum formula and chunk `.npz`
  files are keyed by it, so the chord value is the trainer-consistent one; deleting the
  line would make run1's `v['s']` disagree with run1's own chunk boundaries. The two
  parameterisations differ by ≤2.3 m, and the only locally steep stretch of the live
  field is exactly where they still coincide. (Minor residual: `verify_reloc.py`
  samples the field by pose-track `s` while `apply_reloc` applies it by chord `s` —
  worth two lines after launch, not a deletion.)
- `hist` (`reloc2.py:254`, `:296`) is appended and never read — a dead vestige of the
  removed velocity extrapolation, not a defect.

**Trainer and probes (the parts that are right).**
- Honouring the split does not destabilise chunking: 27–157 training views per chunk
  (all > `min_views` 12), `ncore` unaffected, still 19 trained chunks, every held-out
  view has an image and a mask on disk, and the probe call is wrapped in `log.safe`.
- The empty-mask views do **not** waste meaningful GPU time (median 73 ms vs 1719 ms —
  the frustum is empty, so there is nothing to rasterise), do **not** bias the loss
  figures (`splat_figs.py:88` already filters `r[key] > 0`), do **not** corrupt the
  probe (the `valid.sum() < 5000` gate drops the dead view, `n` goes 8 → 7), and do
  **not** dilute densification. The exported geometry is untouched: dead views lie
  entirely outside the exported core. What is real is the iteration-budget shortfall
  (B3) and the ~10 %-low logged `support`.
- The probe exposure/pose asymmetry (B2's second half) is **recoverable post hoc** and
  smaller than first claimed: measured pose deltas are 0.80–1.17 px median (within the
  ±4 px search that bought only +0.29 dB), a free affine refit is worth ~+0.5 dB beyond
  a shared gain, and the smoke run shows a 0.52 dB gap with pose refinement and
  exposure fitting provably switched off (`pose_warmup 800 > iters 400`). It is fixed
  in B2 because it is free to fix there, not because the runs would be invalid without
  it. Test-time least-squares exposure fitting on holdout views was the wrong fix —
  it is test-time optimisation and can flip the sign of the gap.
- **Opacity reset cannot junk the probe curve.** Even when a reset lands one step
  before a probe, every gaussian is clamped to α ≤ 0.01, so reaching accumulated
  α > 0.9 needs ~229 overlapping gaussians; `valid.sum() < 5000` skips every view and
  `if not ps: return None` writes no record. The outcome is a missing sample, not an
  ~8 dB outlier, and `opacity_reset` is logged with `it = it+1`, which joins exactly to
  the probe's `it`. `--reset_every 0` is the launch convention anyway. Separately,
  `probe_every=500` being a multiple of `refine_every=100` biases every probe sample
  identically and distorts no trend.
- The **gsplat 1.5.3 `reset_every` bug** (`step % reset_every == 0 & step > 0`
  reducing to `and (0 > 0)`) is real, is ours to work around, and the workaround is in
  place.

**Not R5's problem (deferred to §3, confirmed as real):** merged-list chunking from
`path_arclen`, block-leakage under merged runs, the origin-gauge solve, the stuck
jump gate, the endpoint-hold in `apply_reloc`.

---

## 6. OPEN QUESTIONS

1. **What is the true run1→run2 correction?** Identity is measured at 0.66–1.52 m
   nearest-neighbour distance (against run2's 0.0129 m point spacing), but the live
   solver has accepted 5 of 103 windows and is frozen at ~1.09 m, and the per-window
   displacement it reports is not the physical one (§3 R1). Whether the truth is ~1 m
   or near zero is unsettled, and applying ~1 m where truth is ~0 is as harmful as the
   reverse. Settle it by re-running `reloc2.py` after R1/R2 and requiring
   `verify_reloc.py` to exit 0 — not by reading the solver's own residual.
2. **What should `lam_along` / `lam_lat` / `lam_rot` be in the recentred gauge?** Their
   current values were tuned in a gauge where their effective strength varied by
   1.1×–1,780× across the run, so they carry no information about the right values
   afterwards. They need calibration against an origin-invariant along-track
   information figure — the translation Schur complement of the *weighted* `H` in the
   recentred frame, `S = H_tt - H_tr H_rr⁻¹ H_rt` (dimensionally m⁻², so its
   eigenvectors and condition number are comparable between windows), reporting
   `e1'Se1` and the ratio `(e1'Se1)/(e2'Se2)`. A recentred synthetic gives a stable
   0.067 at every window; the real number is unmeasured.
3. **Is 15,000 iterations still the right budget once the dead views are removed?** The
   ablation that justified it delivered ~13.4k effective supervising steps, not 15k, so
   the 5k→15k curve was measured at a slightly different x than labelled. R5's own
   probe curve will answer it — provided B1, B2 and B4 are in.
4. **Does the A3 (15k) verdict strengthen under pose de-biasing?** De-biasing by each
   model's own measured offset suggests the b1 ρ tie becomes a ~14 % A3 advantage and
   the coh gap 1.23× → ~1.6×, but that is an inferred de-bias, not a measurement. Only
   re-running A1 and A3 with `--poses` settles it. For full-map runs the de-bias is
   irreducibly approximate: ~a third of views fall in the 15 m chunk overlap and carry
   two different pose deltas, so no single refined pose is exactly right.
5. **What is the corrected power-spectrum curve?** The published five numbers are
   superseded but no replacement has been computed, and the derived sharpness layer
   (MTF50, effective GSD in cm, PSF sigma) is blocked on it. The direction is known —
   lower at both ends — the magnitude is not.
6. **Does the R5 schedule still fit?** B3 converts ~10 % of iterations from no-ops into
   real work, so 23–32 h becomes ~25–35 h. If R6 is queued behind R5 plus the ~14 h of
   planned short runs, confirm the window before committing.
7. **Is a run2-only-at-1.0 m arm worth 1.2 h to make R6a interpretable?** Without it,
   neither sign of R6a-vs-R5 is attributable to angular diversity. The audit's view is
   yes; the schedule decision is the operator's.

## 7. CAUGHT DURING THE CAMPAIGN: two queue bugs, found 2026-12-10

Both found by reading the live queue against the deliverable rather than by
anything failing. Neither would have raised an error.

### 7.1 R5 was never going to run

`splat_compare.py` is invoked at the end of `campaign.sh` with

    R1_baseline,R2_capacity,R3_iterations,R4_artifact,R5_full15k,R6a_controlled,R6b_maxq

and `R5_full15k.sh` has existed since 19:32 -- but **nothing in the queue ever
invoked it**. Grepping the live script for `R5` returned exactly one hit: that
comparison line. The campaign would have run to completion, produced its
cross-run figures, and silently omitted one of the seven runs -- the full 1.14 km
map at 15,000 iterations, which is the headline deliverable of the whole
campaign and the baseline R6a is defined against.

Fixed by inserting R5 after the ablation block and before the run1 harvest. It
goes there and not later for two reasons: R6a is specified as "matched to R5's
view count", so R5 is the control R6a is measured against; and R5 introduces no
new dependency, whereas everything after it (run1 harvest, the merge, the
photometric pose registration) is untested.

### 7.2 `done_already` marks a 19-chunk run complete after 1 chunk

    done_already(){ [ -f "$1/chunk_000.npz" ] || [ -f "$1/chunk_002.npz" ]; }

This is correct for a single-chunk ablation, which trains chunk 2 and writes
`chunk_002.npz`. It is wrong for a full-map run, which writes `chunk_000.npz`
after the **first of 19 chunks**. Four runs are full-map -- R1 (5,000 iters,
~7.5 h), R5 (15,000 iters, ~23 h), R6a and R6b -- and all four were guarded this
way. Any restart of the campaign would have skipped them at 1/19 complete and
reported success.

This mattered immediately: the R5 fix above required restarting the supervisor,
which is exactly the event that would have triggered it.

The fix cannot key on a chunk filename, because the chunk count is not known in
advance -- the tail-merge loop in `splat_train.py` deletes the final edge when
the last bin falls under `--min_core`, so the highest chunk index varies. The
trainer writes a `run_end` record only after the whole chunk loop finishes, and
metrics are append-only per session, so a resumed run still ends with exactly
one:

    done_full(){ [ -f "$RUNS/$1/train.jsonl" ] && grep -q '"kind": "run_end"' "$RUNS/$1/train.jsonl"; }

Applied to R5, R6a, R6b and the R1-R4 backfill loop. R1 is the only backfill
that is full-map (it reproduces the configuration behind `splat_fly.mp4`); R2-R4
are chunk-2 ablations, and `done_full` is correct for either shape.

**Pattern, third instance.** This is the same failure as S0's path bug and the
dead opacity-reset guard: a check that passes while doing nothing. Exit status
was 0, no log line was printed, and the artefact that was supposed to prove
completion existed. `verify_arm` was written after the S0 bug to check artefacts
rather than exit codes; it needs the same treatment -- for a full-map run it
checks `chunk_002.npz`, which is as weak a sentinel as the guard was.

### 7.3 Editing the live script, avoided this time

`campaign_LIVE.sh` was mid-execution. Bash reads a script by byte offset as it
runs, so editing it in place shifts the offsets of everything after the edit --
the mistake that ran an arm twice earlier in this project. The source
(`campaign_RUNNING.sh`) was edited instead, syntax-checked with `bash -n`, and
swapped in by a supervisor that waited for the arm boundary, killed the old
supervisor, and relaunched from the corrected copy. The queue's per-arm guards
make kill-and-relaunch idempotent, which is what makes this safe.

### 7.4 E1_eval3d crashed in 27 seconds: packed mode is incompatible with 3D evaluation

    assert packed is False, "Packed mode is not supported with UT."
      -- gsplat/rendering.py:357

`with_eval3d` evaluates the gaussian response in 3D using an unscented
transform, which needs the dense `[C, N]` layout; this trainer passes
`packed=True` everywhere for memory. The arm died before iteration 1, and
`verify_arm` caught it correctly -- "NO MODEL", "NO EVALUATION", "only 8 figures
(expected >=40)" -- which is the first time that check has earned its keep on a
real failure rather than a contrived one.

Four call sites had to change together, and only one of them is a rasterizer:

| file:line | call |
|---|---|
| `splat_train.py:156` | `_probe_render` -- probes would have crashed too |
| `splat_train.py:665` | the training rasterization |
| `splat_train.py:721` | `strat.step_post_backward(..., packed=...)` |
| `splat_eval.py:165` | evaluation -- would have crashed even if training had worked |

The third is the dangerous one. `DefaultStrategy._update_state` uses `packed` to
decide how to read gradients out of `info`: packed takes `info["gaussian_ids"]`
with `grads` as `[nnz, 2]`, unpacked selects on `info["radii"] > 0` with `grads`
as `[C, N, 2]`. Flipping the rasterizer without the strategy would **not
crash** -- it would silently misattribute every gradient and densify against
noise, producing a plausible-looking arm with meaningless contents. Resolved
with a single module-level `PACKED = [True]`, set from `--eval3d` beside the
existing `RMODE`/`E3D` globals, and read at all three training sites.

Same family as every other bug in this document: the loud failure was trivial
(an assert, 27 seconds, caught) and the quiet one next to it would have been
unfalsifiable from the outputs.

### 7.5 `pgrep -f` matched a SHELL, and the campaign idled for 31 minutes

The GPU-exclusivity guard was:

    while pgrep -f "splatenv/bin/python -u .*splat_train.py" > /dev/null; do
      sleep 120
    done

`pgrep -f` matches the pattern against the **whole command line of every
process**, and a shell's command line contains whatever text it was asked to
run. A helper script was written with a heredoc that contained, as a literal
line, `pkill -f "splatenv/bin/python -u .*splat_train.py"`. The shell that wrote
it stayed alive. From that moment the guard matched that shell forever.

Observed: M1 finished at 02:01:43, the log printed "waiting for exclusive GPU"
once, and the campaign then sat for **31 minutes** with `utilization.gpu = 0%`,
`nvidia-smi --query-compute-apps` empty, and no trainer process in existence.
Nothing failed. No error was printed. The log's last line was a legitimate
status message, which is what made it look healthy.

`guard_exclusive()` in `common.sh` had the same defect, with two `pgrep -f`
calls on the same kind of pattern. That one is worse: it is called by R5, R6a,
R6b and the R1-R4 backfills -- the long runs -- and its failure mode is
`REFUSING TO START`, so a poisoned pattern would have aborted a 23-hour run
rather than merely delayed it.

**The first fix was also wrong, in the opposite and more dangerous direction.**
It filtered on `/proc/PID/exe`, reasoning that a resolved binary path cannot be
faked by a shell's arguments. That is true, but a virtualenv's `bin/python` is a
*symlink*: `/proc/PID/exe` resolves to `/usr/bin/python3.10`, so the pattern
`*/splatenv/bin/python*` matched nothing and `trainer_pids` detected **no
trainer at all**. Caught by testing it positively against a trainer that was
running at the time, rather than only checking that the false positive was gone.

A false negative here is worse than the original bug. The original stalled the
queue on an idle GPU -- wasteful, visible, harmless to the data. A detector that
never fires means `wait_gpu` never waits and `guard_exclusive` never refuses, so
two runs can share the GPU. Device-wide power and utilisation cannot be
attributed per process, which is the whole reason these runs are serial; 62% of
R5's telemetry was already lost to sharing once.

The working version keys on **argv[0]**:

    trainer_pids(){
      local d a0
      for d in /proc/[0-9]*; do
        [ -r "$d/cmdline" ] || continue
        a0=$(tr '\0' '\n' < "$d/cmdline" 2>/dev/null | head -1)
        case "$a0" in */splatenv/bin/python) ;; *) continue ;; esac
        if tr '\0' '\n' < "$d/cmdline" 2>/dev/null | grep -qx '.*/splat_train\.py'; then
          basename "$d"
        fi
      done
    }

argv[0] is the interpreter actually invoked -- `.../splatenv/bin/python`, before
any symlink resolution -- while a shell's argv[0] is `bash` whatever its script
text contains. The script path is then matched with `grep -x` against individual
NUL-separated arguments, so a line of embedded script text that merely ends in
the same filename cannot match either.

Verified in both directions, which is the part the first attempt skipped: a live
trainer is detected, and a shell carrying the old pattern adds nothing to the
count.

**The lesson is about the tooling, not the queue.** Every previous bug in this
document was in the experiment; this one was introduced by the process watching
the experiment, and it cost more wall-clock than any of them. Monitoring
commands have to be written so they cannot match themselves -- `pgrep -f`,
`pkill -f` and `ps | grep` all share this hazard, and a second instance of it
(`pkill -f swap4.sh` killing the shell that ran it) occurred the same night.

### 7.6 The deliverable video would have been rendered in the wrong mode

Found while wiring the campaign's winning configuration into R5. Not a crash --
it would have produced a complete, plausible, quietly worse video.

A1 established that `--rasterize_mode antialiased` is the largest single quality
win available (+13.13% held-out coherence, t=+8.11). So R5, R6a and R6b should
train with it. But `_post.sh`, which every long run calls to produce its
metrics and its fly-through, invoked both tools with no mode argument:

    $PY $P/splat_eval.py  --model "$OUT" ...        # defaults to classic
    $PY $P/splat_fly.py   --model "$OUT" ...        # defaults to classic

`splat_fly.py` does accept `--rasterize_mode`; it just defaults to `classic`
and nothing was passing it. A gaussian's opacity is fitted to whatever 2D
dilation compensation was in force during training, so the consequences were:

- **the metrics** would understate R5, and make it incomparable to the arms it
  was configured from (the `ablate` function in `campaign.sh` already handles
  this correctly, with a comment explaining exactly why -- the long-run path
  simply never got the same treatment);
- **the video** -- the actual deliverable, the thing the goal is about -- would
  have been rendered in classic mode, discarding the +13% sharpness the 23-hour
  run was configured to gain. The file would have looked fine. There would have
  been nothing to compare it against.

Fixed with one parser in `common.sh`, `load_winner_args`, which reads
`winner.args` and sets `WARGS` for the trainer plus `RMODE`/`E3D` exported for
`_post.sh`. `_post.sh` now passes the mode to both `splat_eval.py` and
`splat_fly.py`, defaulting to `classic` when unset -- so R1-R4, which reproduce
pre-campaign configurations and must not change, are unaffected. Verified: the
parser resolves `rasterize=antialiased eval3d=0`, R5/R6a/R6b call it, and none
of R1-R4 reference it.

`winner.args` is a file rather than a hardcoded flag list so that the result of
N1-N4 can be applied without editing a script while the queue is in flight --
the hazard from 7.3. It carries the evidence for each flag in comments,
including why `--lr_decay` is deliberately absent despite being in M2.

**This is the fourth bug of the same shape in this project**: S0's path bug, the
dead opacity-reset guard, `done_already` on full-map runs, and now this. Each
one produced output that looked like success. The pattern is that *defaults*
are where the silence lives -- a flag nobody passes, a guard that is always
false, a sentinel that always exists.
