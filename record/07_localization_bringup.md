# Localization bring-up — layer 1

**2026-08-19.** Work moved off the Jetson to `asaslabs`. Scope was deliberately
one layer: get Autoware localizing against the Brooklyn Commons map, offline,
from recorded data. No planning, no control, no actuation, no motor commands.

## Why the work moved to asaslabs

The Jetson holds a Brooklyn Commons **map** but only a **parking-lot** bag.
Those cannot be combined — different physical places. `asaslabs` holds both
halves plus far more headroom.

| | Jetson AGX Orin | asaslabs |
|---|---|---|
| Arch | aarch64, JetPack 6 | x86_64, Ubuntu 22.04.5 |
| CPU / RAM | 12 core / 32 GB | **24 core / 62 GB** |
| GPU | integrated | **RTX 5090, 32 GB** |
| Free disk | 62 GB | **1.4 TB** |
| Commons source bag | absent | **present** |

Reached over Tailscale: `asas_labs@asaslabs`, `100.103.244.69`, ~61 ms.
The Jetson's key was added to `authorized_keys` there.

Offline localization correctness is machine-independent. Only timing and
throughput results need re-confirming on the Jetson afterwards.

## The Commons source bag, identified by fingerprint

The map had no provenance record. `transformations.pcd` — LIO-SAM's
post-loop-closure keyframe poses — carries a `time` field. Decoding it gave an
exact signature:

```
first keyframe   2026-04-15 19:44:38
last keyframe    2026-04-15 20:02:41
span             1082.3 s, 2129 keyframes
trajectory       150 m x 86 m, 1406 m of path, 1.30 m/s mean
z range          0.0 - 0.3 m   (flat site; origin at the sensor start pose)
```

`~/jetson_data/maps/map_20hz_2miles` starts `2026-04-15 19:44:38`, duration
1084.3 s. **Exact match.**

```
31 GB, sqlite3, 129,178 msgs
  /ouster/points    20,834   1024 x 32, point_step 48, frame os_lidar
  /ouster/imu      108,342   frame os_imu
  /ouster/metadata       1
  /tf_static             1   os_sensor->os_lidar, os_sensor->os_imu
```

Three things worth knowing:

- **Per-point `t` is present.** The April data is deskewable — the fault that
  destroyed the 2026-07-31 run (see `04_failures_caught.md`) is absent here.
- **19.21 Hz against a nominal 20 Hz — about 4% loss.** Far cleaner than
  `lot_run_2`'s 13-26%. Nothing else was competing for bandwidth.
- **`1024 x 32`, not 128.** The map was built from 32-beam data. Replaying the
  same bag is self-consistent, but the live kart runs 128 beams at 10 Hz
  against a 32-beam-derived map. Fine geometrically; re-confirm on the vehicle.

**No GNSS and no Xsens in this bag** — both were integrated in August. So the
Xsens twist experiment and GNSS-referenced scoring cannot run on Commons data.
They need `lot_run_2` and a self-built lot map.

Ground truth is free: `transformations.pcd` is in the exact frame of
`pointcloud_map.pcd`, and LIO-SAM ran with `baselinkFrame: os_sensor` and
identity extrinsics — so those poses *are* the sensor pose in the map frame,
directly comparable to NDT output with no frame algebra.

## What is wrong with the localization chain

All of this predates the August sensor work; the chain was last touched in April.

### 1. The velocity fed to the EKF is derived from the EKF's own pose input

`vehicle_interface_stub.py:103-124` differentiates
`/localization/pose_estimator/pose` — the NDT output — into
`/vehicle/status/velocity_status`, which flows through
`vehicle_velocity_converter` → `gyro_odometer` → `ekf_localizer`, whose output
returns to NDT as its initial guess. Nothing outside that loop can contradict a
bad NDT result. The kart has no wheel encoder (CAN silent), which is why the
stub exists at all.

**The deadband is the concrete problem.** Line 32:

```python
MIN_VEL_THRESH  = 0.8     # below this m/s -> report zero
```

Below 0.8 m/s it publishes exactly `0.0`, and also zeroes the yaw rate, zeroes
the steering, and wipes the position history — costing another full scan to
recover. The Commons run **averaged 1.30 m/s**, so a large fraction of it sits
under the threshold. During those stretches the EKF is told "stationary, not
turning" while the kart is moving at ~1 m/s and turning. At 20 Hz that injects
65 mm of error per scan, worse right after a reset.

### 2. `base_link -> os_lidar` is placeholder car geometry, ambiguous by 180 degrees

`sensors_calibration.yaml` (z = 2.0) and `sensor_kit_calibration.yaml` (z = 1.4)
compose to **3.40 m above `base_link`**, x = +1.36 m, yaw ~178 deg. Unedited
Autoware sample-car values. Separately, the URDF places `os_lidar` at identity
from `os_sensor`, while the bag's recorded `tf_static` says `(0, 0, 0.03618)`
with a **180 deg yaw** — so that 180 deg may be applied once, twice, or not at
all depending on which source wins.

A constant wrong **translation** is harmless to NDT: applying a rigid offset to
every point does not change the cloud's shape, so fit quality, iteration count
and score are identical and the reported pose is simply offset.

A wrong **rotation** is not harmless. `gyro_odometer` rotates the IMU angular
velocity into `base_link` through this chain, so a 180 deg error **sign-flips
omega_z**. And with `enable_yaw_bias_estimation: true` the EKF then chases a
gyro bias that does not exist, corrupting the prediction NDT uses as its
starting guess. This is the failure mode that looks fine parked and diverges as
soon as the kart turns.

**No recorded data can resolve the 180 deg question** — it needs someone to look
at how the sensor is physically bolted to the kart.

### 3. Deskewing is impossible in the current chain

`ouster_to_xyzirc.py` repacks to 16-byte `PointXYZIRC` and drops `t`. Rotation
dominates the smear and is range-proportional: at 0.35 rad/s over a 50 ms scan,
a point at 30 m is displaced ~525 mm, at 50 m ~875 mm — against an NDT voxel
`resolution` of 2.0 m. Those far returns are exactly what makes yaw observable.

### 4. NDT parameters documented but never applied

`install.sh:34-45` was meant to set NVTL `2.3 -> 1.5` and `num_threads 4 -> 8`.
It targets the wrong `src` path, so it never took effect — yet `README.md` and
`docs/ndt_ekf.md` both document the changed values as live.

### 5. Pose initialization works by accident

`gnss_enabled` defaults `true` and nothing publishes
`/sensing/gnss/pose_with_covariance`, so `automatic_pose_initializer` errors in
a loop. It is masked only because `initial_pose:=[...]` is picked up as an
*undeclared* launch configuration. Undeclared args do propagate — documented
`IncludeLaunchDescription` behaviour — so `gnss_enabled:=false` can be passed
the same way, which is cleaner.

## Blockers found on asaslabs

### Autoware was only half-built

`ros2 pkg prefix autoware_launch` returned "Package not found" despite the files
existing. Cause: **246 of 506 install directories are on `AMENT_PREFIX_PATH`;
the rest are stale leftovers with no matching `build/` directory.** 492 packages
in `src`, only 245 ever built. `autoware_launch` and `autoware_vehicle_msgs`
were both among the missing.

Fix in progress: `~/harness/build_localization.sh` builds only the localization
subset via `--packages-up-to` — perception, planning and control are excluded
because the harness never launches them.

### `net.core.rmem_max` is 212992 (208 KB) — same class of bug as the Jetson

`/ouster/points` messages are ~6.3 MB at 32 beams, ~25 MB at 128. An explicit
Cyclone `MinimumSocketReceiveBufferSize` of 64 MB made `rmw_create_node` **fail
outright**, so nothing started at all. The config now requests a `max` without
an unmeetable `min`, and node creation is verified working.

**Still needs doing, on asaslabs, with sudo:**

```bash
echo 'net.core.rmem_max=134217728' | sudo tee /etc/sysctl.d/60-ros.conf
sudo sysctl --system
sysctl net.core.rmem_max        # expect 134217728
```

Until then the DDS receive buffer is far too small for the point clouds.

## What was built

Everything lives in `asaslabs:~/harness/`. Nothing existing was modified except
`num_threads: 4 -> 8` in `ndt_scan_matcher.param.yaml` (original kept as
`.orig`). The live `Buggyscripts/ouster_to_xyzirc.py` is untouched and remains
the reference.

| File | Purpose |
|---|---|
| `env.sh` | Sourced by every terminal — paths, DDS, bag/map/ground-truth vars |
| `cyclonedds.xml` | Receive-buffer sizing, with the rmem_max caveat documented inline |
| `qos_override.yaml` | Forces `/ouster/points` RELIABLE on replay for reproducibility |
| `ouster_to_xyzirc_offline.py` | Converter fork — see below |
| `imu_relay_offline.py` | `/ouster/imu` -> `/sensing/imu/imu_data`, frame rewritten |
| `velocity_stub.py` | Velocity from NDT pose, with `--min-vel` exposed for the A/B |
| `1_play.sh` … `4_record.sh`, `resume.sh` | One script per terminal |
| `smoke_test.sh` | Headless end-to-end check |
| `build_localization.sh` | The subset build |

### The converter fork, and why each change exists

1. **RELIABLE QoS both sides.** The bag offered `/ouster/points` BEST_EFFORT;
   replaying that faithfully reproduces live frame loss, which would confound
   "NDT is bad" with "the harness dropped frames".
2. **Publishes `frame_id = 'base_link'`, not `os_lidar`.** This is the whole
   extrinsics strategy in one string: `base_link` then *is* the LiDAR, NDT
   short-circuits its transform (`source == target`), and the placeholder 3.40 m
   calibration cannot affect the result. Valid because the map was also built in
   the LiDAR frame. It also makes NDT output directly comparable to
   `transformations.pcd`.
3. **Drops `range == 0` returns.** The live script emits them as literal
   `(0,0,0)` points, planting a spurious dense voxel at the sensor origin.
4. **`reshape(-1)` instead of `flatten()`** — `flatten()` always copies.

Optional `--deskew` applies a closed-form correction. Autoware's own
`distortion_corrector` is not usable: it demands a field literally named
`time_stamp` plus `azimuth`/`elevation`/`distance`, and it integrates
incrementally so it needs time-monotonic point order — which the Ouster's `t` is
not, along either axis. Sorting 131k points per frame is not affordable.

### Launch shape, and two counterintuitive flags

`logging_simulator.launch.xml` rather than `autoware.launch.xml`, because it
already sets `use_sim_time:=true` and `system_run_mode:=logging_simulation`.

**`use_sim_time` is not optional.** NDT (`timeout_sec 1.0`) and `gyro_odometer`
(`message_timeout_sec 0.2`) both compare `now()` against message stamps. With a
2026-04 bag and today's wall clock, every check fails and all three nodes
silently publish nothing.

**Start the player before Autoware, paused.** `PoseInitializer`'s constructor
publishes `/initialpose3d` stamped `now()`; with `use_sim_time` and no `/clock`
ever published, that is **0**, so the EKF initializes at t=0 and the bag then
jumps it to t=1.776e9.

`vehicle:=true` and `sensing:=true` look wrong for a localization-only run but
are required:

- `vehicle` is the only thing that starts `robot_state_publisher`, i.e. the TF
  tree. Its `vehicle_interface.launch.xml` is an empty stub, so it costs nothing.
- `sensing` is the only producer of
  `/sensing/vehicle_velocity_converter/twist_with_covariance`, which
  `gyro_odometer` hard-requires. The LiDAR driver inside is `launch_driver`-
  guarded and stays off.

`/tf` is **not** replayed — the bag carries `world -> imu_link` at 100 Hz which
would fight Autoware's own `map -> base_link`. `/tf_static` is not replayed
either; the URDF supplies those frames, and it sits 5.4 ms into the bag so any
`--start-offset` would skip it regardless.

## The runs planned

| run | change | isolates |
|---|---|---|
| A0 | `--min-vel 0.8` | today's live behaviour, the baseline |
| A1 | `--min-vel 0.05` | how much damage the deadband alone does |
| C  | A1 + `--deskew` | value of motion compensation |

**Prediction recorded in advance, so it is falsifiable:** A0 is badly degraded
and A1 recovers most of it. If that holds, the deadband was the bug and the scan
matcher was never the problem.

## How to watch it

RViz, in 3D — the 7.5 M-point Commons cloud, the live scan overlaid, and the
vehicle pose moving along the path as the bag replays.

**The thing to watch: does the live scan sit on top of the map?** Walls on
walls, curbs on curbs, one world. If you see the world **doubled** — two copies
of every wall sliding apart — localization is failing. Jumps or teleports mean
NDT is losing lock and re-acquiring.

The numbers come from the scoring pass: median position error against
`transformations.pcd`. Under 0.20 m is good; over 0.50 m means the pipeline is
manufacturing the error, not the world.


## RESULT — localization was failing, and the cause was a sign

The harness found it on the first scored probe. Ground truth made it visible:

```
LIO-SAM keyframe 0   yaw =    0.00 deg
direction of travel        = -176.49 deg
```

The vehicle's body yaw is 0 but it travels along **-x**. The Ouster is mounted
180 deg from the direction of travel, and LIO-SAM built the map with identity
extrinsics (`extrinsicRot: I`), so the map inherits that convention.

`vehicle_interface_stub.py` computes velocity as `math.hypot(dx, dy)` — **always
positive**. In a frame where forward is -x, that tells the EKF the kart is moving
forward at 1.3 m/s while it is actually moving backward at 1.3 m/s. Every
prediction is wrong by twice the speed, so NDT gets an initial guess that is
worse than no guess at all.

Fix: project the displacement onto the current heading instead of taking its
magnitude. Signed, and correct in any frame.

```python
yaw = atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
raw = ((x - px)*cos(yaw) + (y - py)*sin(yaw)) / dt
```

### Before and after, same 90 s window, nothing else changed

| metric | before | after | Tier-1 gate |
|---|---|---|---|
| NVTL median | 1.770 | **3.109** | > 2.3 |
| scans below the 2.3 gate | **91.2%** | **0.0%** | < 1% |
| iteration_num median (max 30) | 23 | **4** | <= 6 |
| initial_to_result_distance median | 1.049 m | **0.042 m** | < 0.30 m |
| exe_time median | 3.1 ms | 1.1 ms | < 30 ms |
| ndt_pose published | 64 / 783 | **783 / 783** | >= 98% |
| pose at end of window | (2.7, -0.5) | **(-49.5, -1.3)** | — |
| ground truth at that point | — | (-47.1, -1.1) | — |

NDT was never the problem. It was computing a match every scan and correctly
refusing to publish it, because the score sat below the convergence gate — the
silent-failure mode this project keeps running into. Execution time was 3 ms
throughout; compute was never a constraint.

**The stated prediction was wrong and is recorded as such.** The plan predicted
the `MIN_VEL_THRESH = 0.8` deadband would be the dominant fault and that A1 would
recover most of the loss. The 91.2%-failure run above already had the deadband
removed (`--min-vel 0.05`). The deadband is real and still worth fixing, but it
was not what was breaking localization.

### What this means for the demo

The 180 deg mounting question was listed as the highest-risk unresolved item,
supposedly needing a tape measure. **It is now resolved from data** — the
keyframe yaw against the direction of travel settles it for this sensor mounting.
It still needs confirming physically before the kart drives, because the mounting
may have changed since April.


### Visual confirmation, 2026-08-19

A 91 s screen recording of the run was reviewed frame by frame. What it shows:

- The **cyan trajectory trail follows a real walkway** in the map over the whole
  window, curving with the path edge rather than cutting across it.
- The **live scan (red) sits on the map's paved surface**, bounded by the same
  walkway edge as the map geometry. No doubled world, no offset second copy —
  which is the signature of a failing match.
- Motion is smooth. No jumps, teleports or snap-backs, so NDT is not losing lock
  and re-acquiring.
- Reported speed holds at 4-5 km/h (1.1-1.4 m/s) against the ground-truth mean of
  1.30 m/s. Steering stays within about +/-4 deg and moves continuously.

One cosmetic artefact: the vehicle rendered in RViz is the **Lexus RX450h mesh**
at sample-car dimensions, so it looks enormous relative to the walkway. That is
`vehicle_info.param.yaml` and `lexus.dae` still being placeholders. It has no
effect on localization but will matter for planning and collision checking.

### RViz plugins

`rviz2` itself is stock `ros-humble-rviz2` from apt — not built here. Autoware
contributes plugins and the `autoware.rviz` config. Four plugins were missing
after the subset build and were added:
`autoware_planning_rviz_plugin`, `tier4_adapi_rviz_plugin`,
`tier4_datetime_rviz_plugin`, `autoware_bag_time_manager_rviz_plugin`.
Without them RViz starts but logs plugin-load errors and drops panels.

### Scoring

`~/harness/score_run.py` implements Tier 1 (internal health) and Tier 2
(trajectory vs `transformations.pcd`), and exits 0 / 1 / 2 for
all-pass / marginal / fail. Tier 2 needs no spatial alignment: LIO-SAM ran with
`baselinkFrame: os_sensor` and identity extrinsics, and the harness converter
labels clouds `base_link`, so the two are the same quantity by construction.

`~/harness/full_run.sh` runs the complete 18-minute window headless and records
only the small scoring topics.


### Full 18-minute scored run — 2026-08-19

`NAME=a1 MIN_VEL=0.05 RATE=1.0 bash ~/harness/full_run.sh`, then
`score_run.py ~/harness/runs/a1 --gt .../transformations.pcd`.

```
TIER 1 — internal health
  window 1083.3 s, 20808 NDT poses (19.21 Hz)   = input scan rate exactly
  NVTL median (gate 2.3)              3.122     PASS
  NVTL below gate %                    0.00     PASS
  iteration_num median (max 30)         4.0     PASS
  iterations at cap %                  0.39     PASS
  exe_time p99                      2.98 ms     PASS
  init_to_result p99                0.555 m     MARGINAL

TIER 2 — vs LIO-SAM ground truth (20788 compared poses)
  median 2D position error          0.035 m     PASS
  p95 2D position error             0.097 m     PASS
  max 2D position error             0.744 m     PASS
  p95 yaw error                     0.295 deg   PASS
  time with error > 1.0 m            0.00 s     PASS

  path length: NDT 1429.4 m   truth 1405.7 m   ratio 1.0169
```

Median position error 3.5 cm against a 20 cm gate, never above 1 m across
1,406 m of driving including every turn and loop closure. NDT published on every
scan — 20,808 poses at exactly the input rate, nothing dropped or rejected.

**The MARGINAL is the informative one.** `init_to_result p99 = 0.555 m` says that
in the worst 1% of scans the EKF prediction was half a metre out and NDT had to
recover it unaided; the median was 4 cm. That residual is the circular velocity
still being derived from NDT's own output, showing up at sharp turns. It is
precisely what the Xsens twist source fixes, and that needs a recording with the
Xsens in it. NDT absorbed it without ever losing lock.

**Caveat on what this proves.** Ground truth is LIO-SAM's trajectory from the
same drive, so this measures "NDT in the map reproduces the SLAM run that built
the map". It is a real test — NDT sees only a static voxel grid and a 1500-point
downsample, never the factor graph or the loop closures — but it is not
independent absolute accuracy. That would need a survey or RTK.

**Conclusion: localization is not the hiccup.** It works, to a few centimetres.
The blocker was a sign convention in the velocity stub.

## Still open after this session

1. ~~Raise `net.core.rmem_max` on asaslabs~~ — **done**, 134217728, persisted in
   `/etc/sysctl.d/60-ros.conf`.
2. ~~Finish the subset build~~ — **done**, 292 packages, zero failures.
3. **Scoring script** `score_run.py` — not yet written. The probe
   (`nvtl_probe.sh`) covers Tier 1; Tier 2 against `transformations.pcd` is not
   automated yet.
4. **Confirm the 180 deg mounting physically.** Resolved from data for the April
   sensor position, but the kart should be checked before it drives.
5. ~~Run the full 18-minute window~~ — **done**, all Tier-2 checks pass.
6. **Fix the twist source properly.** `init_to_result p99` is the one marginal
   metric and it traces to the circular NDT-derived velocity. Needs a recording
   containing the Xsens; use signed speed, not the naive body projection (the
   INS heading carries a constant ~22.6 deg offset from the direction of travel).
7. **Run A0 (`--min-vel 0.8`) and C (`--deskew`)** for the comparison table. A1
   alone already passes, so these are now characterisation rather than debugging.
8. **Replace the placeholder vehicle geometry** before layer 2. RViz renders a
   Lexus RX450h because `vehicle_info.param.yaml` and `lexus.dae` are untouched
   sample-car assets.
5. **Xsens twist A/B and GNSS-referenced scoring** need `lot_run_2` and a
   self-built lot map. Deferred until the new recording with the full sensor set.
6. The 32-beam map vs 128-beam live sensor mismatch — re-confirm on the vehicle.
