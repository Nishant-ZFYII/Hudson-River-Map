# Graded voxel, and the node leak that was corrupting runs — 2026-08-20

Continues `09_hudson_handoff.md`. Two things: the "sharper path" item is done and
measured, and a live bug was found that had already destroyed one experiment.

---

## 1. The node leak — found, fixed, verified

**65 orphaned Autoware nodes were running**, from 14 stale launches going back to
Aug 19 16:43: 14 `map_projection_loader`, 14 `map_hash_generator`, 10
`stop_filter`, 10 `vehicle_velocity_converter`, 10 `localization_error_monitor`,
4 `pose_instability_detector`, plus the last run's `ndt_scan_matcher`,
`ekf_localizer` and `gyro_odometer`. All `ppid=1`.

**Cause:** `hudson_localize.sh`'s `cleanup()` pkilled only `component_container`
and `logging_simulator`. Every standalone localization node is its own process
whose command line contains neither string, so none were ever killed.
`verify_map_loads.sh` had the identical gap.

**What it cost:** the interrupted run-2 cross-validation in
`logs/loc_run2/` recorded **0 NDT poses** over the full 1088 s. The signature is
unmistakable once seen — `pose_initializer` logs

```
EKF Activation succeeded
Set user defined initial pose
```

while `ekf_localizer` logs `The node is not activated. Provide initial pose to
pose_initializer` 456 times, starting 0.6 ms after the clock starts. Reading
`ekf_localizer.cpp`, `is_activated_` is set **only** by `service_trigger_node`,
so one node being activated while another reports it is not means the trigger
reached a *different instance of the same node name*. The handoff read this as
"NVTL below the gate, refuses to publish"; it was not that. Nothing was wrong
with the map or the gate — the graph had duplicates.

**Fix**, in both scripts: kill by executable path, and assert the count is zero
before launching, so a dirty graph aborts loudly instead of producing a quiet
null result.

```bash
AW_NODES="$HOME/autoware/autoware/install/[a-z0-9_]*/lib/"
pkill -f "$AW_NODES"
# then: pgrep -cf "$AW_NODES" must be 0, else exit 1
```

**The character class must include digits.** The first version of this fix used
`[a-z_]*`, which cannot match `autoware_twist2accel` — the `2` in "twist2accel".
Ten `twist2accel` nodes therefore survived every cleanup *and* survived the
manual `pkill`, while `pgrep -c` with the same broken pattern cheerfully
reported 0 and the fix looked verified. Any package name with a digit is
invisible to `[a-z_]*`.

Two related traps, both hit here:

- `pgrep -cf <pattern>` **counts the checking shell itself** when the pattern
  appears in its own command line, so `rviz2: 2` can mean one real process. To
  count for real, match `argv[0]` from `/proc/<pid>/cmdline`, not the whole line.
- `rviz2` lives under `/opt/ros/humble/lib/`, not `autoware/install/`, so the
  `AW_NODES` pattern never catches it. `view_map.sh` pkills it separately.

Matching the install path, not a node name, matters — the handoff already records
that `pgrep -f` matches the monitoring shell's own command line. Both launches
are now wrapped in `systemd-run --user --scope -q -p MemoryMax=32G` as the
handoff recommended. Verified: `verify_map_loads.sh` on `hudson_M4_merged`
reports `width: 34097859`, zero errors, and 0 leaked nodes afterwards.

## 2. The NDT gate question is answered without a run

The handoff flagged that the gate was lowered to 1.5 but "never confirmed the
change reached the running node". It does.
`install/autoware_launch/share/.../ndt_scan_matcher.param.yaml` is a **symlink**
to the edited `src/` copy (symlink-install), so editing the source file is
sufficient and no rebuild is needed. It is still 1.5 and must go back to 2.3
(`ndt_scan_matcher.param.yaml.gate23`) once cross-validation is done.

---

## 3. Graded voxel — the "sharper path" fix

**The diagnosis is confirmed exactly.** On a 600-scan tile, near-path ground
density measures **100.0 pts/m²** against a theoretical ceiling of 1/V² = 100.0.
Not near the limit — pinned to it.

```
tile, 600 scans (~50 m)      near-path ground   NN median
flat 0.10 m  (current map)        100.0 pts/m2     0.0579 m
flat 0.05 m                       460.0            0.0315
graded 0.05/0.10/0.20             458.0            0.0315
Brooklyn Commons                  104.0 (median)   0.0395
```

Graded matches flat-0.05 near the path using 35% fewer points, and lands **finer
than Commons**. Visual proof in `previews/sharpness_flat_vs_graded.png`: paving-
slab joints resolve in the graded cloud and are entirely absent in the flat one.
A 0.1 m voxel cannot hold a 2 cm joint.

**Implementation.** `rerender.py` gained `--grade "0.05:6,0.10:20,0.20:inf"` and
`--max-scans N`; `GradedVoxel` keys the leaf size on 2D distance to the path
(2D so railings and facades beside the path also get the fine leaf).

### Two traps found while wiring it

**(a) Every downstream dedup defaults to a flat 0.1 m.** `clean_noise.py` and
`merge_sessions.py` both end in `voxel_dedup(..., 0.1)`. Running a graded render
through the unchanged pipeline would have silently flattened it back and produced
a map indistinguishable from the current one — with no error anywhere. Both now
take `--grade`, and it must be the *same string* in all three places.

**(b) Densifying a concatenated trajectory invents a path that was never
driven.** For the merge, the natural move is to concatenate both sessions'
keyframes and build one KD-tree. `densify_path` resamples along the polyline, so
it interpolates straight through the 1 km gap between run 1's last pose
(−2.5, −7.1) and run 2's first (−123.1, −1018.5), laying ~4,000 phantom path
samples across map that was never driven there. Verified: a point 500 m from
either real path was classified near-path. `GradedVoxel` now accepts a *list* of
polylines and densifies each separately.

### The point budget — the handoff's estimate was wrong

The handoff predicted grading would "keep the total near 34-45 M". It does not,
and the reason is structural: **58% of all points are already within 6 m of the
path** on a 1 km esplanade, so grading saves far less here than it would in open
terrain. Measured renders: run1 **67,955,932**, run2 **71,149,678**.

```
near band   run1 M   run2 M   merged est M
  2.5 m       45.9     45.6        66
  4.0 m       55.1     55.2        80
  6.0 m       63.0     64.7        92     <- chosen
```

Every option is ≥2× the current 34.1 M map; 34-45 M was never reachable. 6 m was
chosen deliberately for full-corridor coverage after a load test showed a 68 M
map publishes cleanly (`width: 67955932`, zero errors, 11.8 GB peak of 63.7 GB).

**Expectations:** NDT resamples onto a 2.0 m voxel grid, so this improves
inspection quality and curb/lane legibility only. It will **not** improve pose
accuracy. Ground-slab sigma is invariant to leaf size and measures registration,
not sharpness — do not judge this work by it.

### Tooling

`build_graded.sh` builds `run1_M5`, `run2_M5`, `hudson_M6_merged_graded`
alongside the M0-M4 set; nothing overwrites `hudson_M4_merged`.
`view_map.sh <map_dir>` opens any package in Autoware RViz.
`compare_sharpness.py` renders the flat-vs-graded zoom.

---

## 3b. The white map "disappearing" in RViz — a display setting, not a fault

Reported as: the point-cloud map is invisible during localization, though it
showed at Brooklyn Commons. **Nothing is wrong with the map, the loader or the
transport.** Verified against a live run: `/map/pointcloud_map` had 1 publisher
and 1 subscriber (rviz2), and `ros2 topic echo --field width` returned all
34,097,859 points on demand.

The cause is `autoware.rviz`'s `PointCloudMap` display:

```
Alpha:    0.2      Size (m): 0.02      Style: Points
```

Commons is 173x117 m, so you view the whole map at once: many points fall in
each pixel and 20% opacity accumulates to solid white. Hudson is 191x**1090** m
and you work zoomed into the corridor, where at ~26 px/m a 2 cm point is
sub-pixel with roughly one point per pixel -- 20% opacity of one white dot on
black reads as black. What you *do* see there is `NDTLoadedPCDMap`
(`/localization/pose_estimator/debug/loaded_pointcloud_map`), drawn rainbow at
0.1 m, which is NDT's dynamically-loaded segment, not the whole map.

Proof: loading the identical topic from the same running system into a plain
RViz at Alpha 1.0 / 0.3 m rendered the full kilometre instantly.

Fix: `~/hudson/hudson_autoware.rviz`, a copy with only that display changed --
Alpha 0.85, Size 0.08 m, Flat Squares. Passed via `rviz_config:=` from
`hudson_localize.sh` and `view_map.sh`. Autoware's own config is untouched, so
Commons is unaffected.

### Two further faults, both scale thresholds Commons never crossed

Stacked on top of the alpha problem, and only found by watching a live run.

**(a) RViz never receives the map when co-launched with the stack.**
`/map/pointcloud_map` is a *single* transient-local sample -- 545 MB for
hudson_M4_merged. Started alongside everything else it simply never arrives.
Measured on one running system, same config, same topic:

```
RViz launched WITH the stack   ->  2.71 GB RSS after 7 min, no map
RViz launched AFTER map loaded -> 13.77 GB within 20 s, full map
```

`ros2 topic echo --once --field width` returned all 34,097,859 points instantly
throughout, so the publisher was always healthy -- which is exactly why this
looked like a display bug. Commons' map is 119 MB and gets through.

Also worth knowing: **`/map/pointcloud_map` has exactly one subscriber, `rviz`.**
NDT does not use it. It pulls tiles from `/map/get_differential_pointcloud_map`
(`map_radius: 150.0`). The whole-map topic is purely for visualisation, so
nothing about localization depends on it.

Fix: `hudson_localize.sh` now launches Autoware with `rviz:=false`, polls until
the map is actually retrievable, then starts `rviz2` itself.

**(b) The camera follows `viewer`, which never moves here.**
Autoware's rviz view targets the `viewer` frame. `tf2_monitor` shows it with
`Average Delay: 1.78e+09`, grouped with `os_sensor` and `sensor_kit_base_link` --
i.e. a *static* transform. The node that normally drives `viewer` is part of the
API layer, which both harnesses disable with `launch_api:=false`. So the camera
sits where the kart started while the kart drives away; observed 448 m of drift
mid-run. Commons is 117 m across, so the kart never left frame.

Fix: `hudson_autoware.rviz` targets `base_link` instead.

**Cost of watching:** with RViz rendering the full 34 M map, NDT's publish rate
drops from 10.0 Hz to ~7.5 Hz. Use `RVIZ=false` for any run being scored.

### RViz memory — why `FAST=1` exists

RViz expands a PointCloud2 to roughly **420 bytes per point**. Measured: the
34 M `hudson_M4_merged` costs **14.3 GB RSS**. `hudson_M6_merged_graded` at
102.7 M would want ~43 GB and be killed by the `MemoryMax=32G` scope. So
`view_map.sh` takes `FAST=1`, which loads `pointcloud_map_view.pcd` (0.3 m
decimated, 2-3 M points) via the launch's `pointcloud_map_file` arg instead.
Measured at 1.70 GB, and indistinguishable when panning a whole map.

```bash
FAST=1 bash ~/hudson/view_map.sh ~/hudson/maps/hudson_M6_merged_graded
```

Note `logging_simulator.launch.xml` does accept `rviz_config` and
`pointcloud_map_file` even though it does not declare them -- the include is
`<group scoped="false">`, so they reach `autoware.launch.xml`.

---

## 4. PCD_MAP_BUILDER_GUI — evaluated, set aside

`~/Buggy/PCD_MAP_BUILDER_GUI`, a Tkinter wrapper around LIO-SAM that stops at
`GlobalMap.pcd`. Not used for Hudson: it exposes **no GPS parameters**, so it
silently reproduces the no-GPS ablation (z drifts to −25.6 m and flatlines on the
clamp), and it plays bags with **no QoS override**, so 6.29 MB clouds drop
silently. No dynamic removal, cleanup, georeferencing, lanelet, merge or metrics.
Fine as bring-up for a *new* site. Do not re-evaluate it from scratch.

One measurement from it is worth keeping, because it independently corroborates
the graded fix — `run1`, same bag and poses:

```
LIO-SAM GlobalMap.pcd   38,454,103 stored / 10,140,656 unique 0.10 m voxels (74% redundant)
                                            23,444,012 unique 0.05 m voxels
rerender.py M0          23,728,043 stored / 23,728,043 unique 0.10 m voxels (2.3x the coverage)
```

`GlobalMap.pcd` looks bigger and is not. But it resolves 23.4 M unique 0.05 m
voxels from LOAM *feature* points alone, after `markOccludedPoints` has already
discarded most grazing-incidence ground returns — so the raw data clearly
supports sub-0.1 m detail near the path, from a completely independent code path.

---

## Still open

- Final graded map numbers (`build_graded.sh` running; ~4 h for both runs).
- Run-2-against-run1_M3 cross-validation, now that the graph confounder is gone.
- **Restore the NDT gate to 2.3** — still 1.5 as of writing.
- NYC planimetrics georeferencing, and semantic segmentation for dynamic removal,
  both untouched. NTRIP for the next recording still outranks all of it.
