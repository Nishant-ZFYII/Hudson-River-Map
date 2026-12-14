# Hudson River Piers map — handoff brief for a session running ON asaslabs

Read this first, then `08_hudson_map_build.md` for the full history.

You are picking up a mapping project that is **already working**. Nine Autoware
map packages exist and load. This brief covers where things stand, what is worth
doing next, and the traps that have already cost time.

Everything lives on this machine under `~/hudson/`. Nothing is on the Jetson
except the written record.

---

## What exists

```
~/hudson/
  slim/run1  slim/run2          slimmed bags (79 GB / 118 GB), LiDAR+IMU+GNSS only
  liosam/run1_gps  run2_gps     LIO-SAM output: GlobalMap, transformations.pcd
  liosam/run1_nogps             the no-GPS ablation baseline
  render/                       re-rendered clouds + range-image caches
  maps/                         9 packages + hudson_M4_merged_tiled
  logs/                         everything
  enu_origin.yaml               FROZEN. Never recompute -- see below.
```

**`~/hudson/maps/hudson_M4_merged` is the production map**: 34,097,859 points,
191 x 1090 m, both runs, cleaned, georeferenced `LocalCartesian`, real 21-lanelet
corridor. Verified loading in Autoware with zero errors.

Tooling in `~/hudson/`: `map_run.sh` (SLAM), `rerender.py`, `remove_dynamic.py`,
`clean_noise.py`, `merge_sessions.py`, `deform_merge.py`, `cross_session_diff.py`,
`make_lanelet.py`, `tile_map.py`, `metrics.py`, `check_traj.py`, `mapio.py`,
`hudson_localize.sh`, `verify_map_loads.sh`, `preview.py`, `compare.py`.

## Quality, measured

```
                     hudson_M4_merged   run1_M3   COMMONS(ref)
points                     34,097,859 20,884,229    7,497,016
extent (m)                191x1090x16 187x1040x16   173x117x22
GROUND SLAB SIGMA (m)           0.041      0.040        0.036
z full span (m)                  23.2       23.2         63.1
```

Localization: run 1 against the merged map gives **7.9 cm median 2D error**,
p95 0.204 m, NDT publishing on 100% of scans.

---

## The four things worth doing next, in order

### 1. Graded voxel re-render — the "sharper path" fix

The user observes Commons' path looks sharper. **It does, and the cause is mine:**
Commons was never voxelized (verified — 7,497,016 unique points of 7,497,016, no
voxel signature at any grid size), while I voxelized Hudson at 0.1 m. A 0.1 m
voxel caps a planar surface at 1/V^2 = 100 pts/m^2; Hudson measures 96-164 and is
sitting exactly on that ceiling. Commons reaches 461 pts/m^2 near the path only
because it has no ceiling.

Proof it is not a quality gap — Commons downsampled to 0.1 m is *worse* than
Hudson at 0.1 m:

```
                    N          pts/0.2-vox   NN median   ground sigma
Commons raw      7,497,016        5.96        0.0395       34.5 mm
Commons @0.10 m  3,450,433        2.74        0.0754       34.8 mm
Hudson  @0.10 m 20,884,229        4.50        0.0610       38-41 mm
```

Also note **ground-slab sigma is invariant to voxel size** (34.5 mm raw vs
31.4 mm at 0.2 m). It measures registration, not sharpness. Hudson is at parity
and there is nothing to fix there. Do not use it as the sharpness target.

**What to do:** modify `rerender.py`'s `voxel_dedup` to take a per-point leaf
size keyed on distance to the optimised trajectory:

- **0.05 m** within 6 m of the path -> ~400 pts/m^2, matching Commons' near-path
  234-461 and NN ~0.033-0.038 m
- **0.10 m** from 6-20 m
- **0.20 m** beyond 20 m

Keeps the total near 34-45 M. A flat 0.05 m would give ~100-120 M and is not
worth it. Commons' own density profile falls 745 -> 517 -> 266 -> 80 pts/m^2
across 2-5, 5-10, 10-20, 20-40 m, so grading reproduces that deliberately.

**Check supply first on one 50 m tile before committing to a full pass.** Hudson
has ~12.3 scans per metre of travel against Commons' 1.5 keyframes/m, so supply
is almost certainly ample — but confirm.

**Set expectations:** NDT works on a 2.0 m voxel grid. This improves inspection
quality and lane/curb legibility. It will not measurably improve pose accuracy.

### 2. Georeference against NYC planimetrics

The map is absolutely positioned to only **+/-2.5 m** (single-point GNSS, never
RTK). NYC publishes a Planimetric Database surveyed from aerial imagery —
*Sidewalk*, *Sidewalk Centerline*, *Curb*, *Pavement Edge*, *Shoreline*,
*Open Space* — at sub-metre accuracy, free.

Aligning the map to surveyed curb/pavement-edge geometry could take absolute
accuracy well under a metre **with no new recording**. Secondary uses: a real
sidewalk-centreline lanelet instead of the driven trajectory, and a surveyed
shoreline to cut water returns more precisely than the current 60 m corridor crop.

- https://data.cityofnewyork.us/City-Government/NYC-Planimetric-Database-Sidewalk/vfx9-tbb6
- https://github.com/CityOfNewYork/nyc-planimetrics/blob/main/Capture_Rules.md

### 3. Finish the cross-validation that was interrupted

Run 2 localized against a map built only from run 1 is the genuinely independent
accuracy test. Status when the machine became unreachable:

- Run 2 starting at t=0 **fails to initialise** — not a coverage problem (run 2 is
  inside run 1's map for 100% of its trajectory), but because it starts at
  N=-1018 where the two sessions disagree most (cross-session p95 10 m there vs
  sub-metre mid-corridor). `hudson_localize.sh` now takes `START=` for this.
- With `START=1200`, NDT converges but NVTL sits at **1.81-1.96**, below the
  stock 2.3 gate, so it computes a match every scan and refuses to publish.
- I lowered the gate to **1.5** — the value this project's `install.sh` always
  intended — but never confirmed the change reached the running node.

```bash
RUN=run2 MAP=$HOME/hudson/maps/run1_M3 START=1200 RVIZ=false SCORE=1 \
  bash ~/hudson/hudson_localize.sh
python3 ~/harness/score_run.py ~/hudson/logs/loc_run2/rec \
  --gt ~/hudson/liosam/run2_gps/transformations.pcd
```

**First verify the live parameter** with `ros2 param get`. If the poses come back
accurate at NVTL ~1.9, the rule is "map both directions, localize either, use the
1.5 gate". If they come back poor, these maps are direction-specific — a real
constraint worth knowing.

**Restore the gate afterwards**: `ndt_scan_matcher.param.yaml.gate23` is the
original 2.3, and leaving 1.5 in place would silently affect the Commons demo work.

### 4. Semantic segmentation for dynamic removal (optional)

Current removal is visibility-based ray-casting: 11.14% removed, clustered at
1.72 m median height, facades intact. It works. Its blind spot is the *stationary*
pedestrian, which is never seen through.

Industry standard is deep semantic segmentation — label points person / vehicle /
vegetation / road and drop dynamic classes — often combined with ground
segmentation plus probabilistic occupancy. The RTX 5090 is idle. Real work, real
gain, but the lowest priority of the four.

Also worth tuning first: faint concentric arcs in the removed-points cloud suggest
it takes some legitimate ground returns at grazing incidence. Raising the vote
threshold above 0.30 is the knob.

---

## Things already established — do not re-derive

- **`poseCovThreshold: 0.0`**, not 25. The gate is `if (cov < thresh) return`, so
  it *skips* GPS while covariance is below threshold. The node-0 prior starts at
  1e8, one factor lands, covariance collapses, and the gate closes forever.
- **`useGpsElevation: true`.** With it false, `addGPSFactor` pins gps_z to the
  current SLAM z with noise 0.01 and nothing corrects vertical drift. Measured:
  z reached -25.6 m median without it.
- **`z_tollerance` is an absolute clamp on map-frame z**, not a rate limit. Set to
  25.0. In the no-GPS ablation you can watch z drift and then flatline at exactly
  -25 m, which is the clamp.
- **`savePCD: false`**; use the `save_map` service (binary, not ASCII).
- **`save_map`'s `destination` is prepended with `$HOME`** and the code then does
  `rm -r` on the result. Never pass an absolute path.
- **LiDAR QoS is RELIABLE/20** in the patched `utility.hpp`. A 128-beam cloud is
  6.29 MB; BEST_EFFORT drops it silently under load.
- **The Ouster is mounted BACKWARD** relative to travel (measured -178.3 deg run 1,
  -172.9 deg run 2). `velocity_stub.py` must use signed projection onto heading,
  never an unsigned speed.
- **The ENU origin is frozen** in `enu_origin.yaml`. Both sessions and
  `map_projector_info.yaml` must share the exact triple. Never recompute it.
- **Cross-session differencing does not work here.** Built and tested: no
  threshold separates "moved" from "seen from the other side" on an out-and-back.
  At 0.5 m it flags 55% of the map; at 2 m it cannot detect a 2 m car. Needs
  same-direction repeat passes.
- **The metrics script's path-length ratio is misleading** — it compares
  trajectories at different sampling densities and inflates the denser one.
  Resample to a common density first. Real scale error is 0.2%.

## Operational traps

- **Do not leave an `until ssh ...; do sleep; done` retry loop running.** One ran
  for 23 minutes and tripped sshd's rate limiting, locking out remote access
  entirely while local shells kept working. That cost more time than any bug here.
- **`pgrep -f` matches the monitoring shell's own command line.** Match on the
  executable path instead. See `/tmp/psreal.sh`. This produced three false
  "still running" readings and one killed run.
- **A stale script instance's `trap cleanup EXIT` will kill a later run's player.**
  Editing a shell script while an instance is running makes bash resume at a stale
  byte offset.
- **`ros2 topic hz` on `/ouster/points` halves pipeline throughput** now the topic
  is RELIABLE. Monitor via `/lio_sam/mapping/odometry` instead.
- **Bound Autoware memory**: `systemd-run --scope -p MemoryMax=32G` around each
  launch, so a stacked run dies cleanly rather than taking the box with it.
- `set -u` breaks `/opt/ros/humble/setup.bash`.

## The recommendation worth more than all four items above

**Turn on NTRIP for the next recording.** The MTi-680G does RTK, the client is
vendored at `~/ros2_ws/src/Xsens_MTi_ROS_Driver_and_Ntrip_Client` on the Jetson,
and NYSNet CORS covers Manhattan free. Every accuracy limit here traces to
single-point GNSS: absolute position +/-2.5 m, and the two sessions could only be
tied to each other at GNSS precision. RTK takes that to +/-0.03 m for one config
file. It would also make cross-session differencing viable.
