# Hudson River Piers — pointcloud map build

**2026-08-19 onward.** A separate project from the Sep 15 Commons demo. Two
recordings of the Hudson River Piers made 2026-08-14 turned into an Autoware map
package, viewable in Autoware RViz the same way the Brooklyn Commons map is.

All work on `asaslabs`. Nothing in any git repo was touched.

## The data

`/media/asas_labs/One Touch/bags/Hudson Piers Data Collection/08152026/`, whose
`data_details.txt` reads:

```
lot_run_2_20260814_113703 pier25 to entrance     294 GiB / 2287.9 s
lot_run_1_20260814_075753 entrance to pier25     226 GiB / 1409.9 s
```

Ouster OS-0-128 at `1024x10`, per-point `t` present (deskewable), 24–34% of
points `range == 0`.

| | run 1 | run 2 |
|---|---|---|
| LiDAR | 9.48 Hz (5.2% loss) | 8.71 Hz (12.9%, degrading to 6.96) |
| stationary | 9.6% | 38.8%, incl. 255 s and 120 s stalls |
| speed median | 0.78 m/s | 0.58 m/s |

**The route is a ~1 km straight corridor, not a loop.** Run 1's path is 1036 m
with a straight-line start-to-end of 1015 m — path/diagonal 1.02. There is no
loop closure inside either run, so the only global constraint is GNSS.

The two runs retrace the same corridor in opposite directions (track-to-track
median 3.01 m, p95 5.37 m), which makes them each other's loop closure. Run 2
also has ~150 m of unique southern excursion.

GNSS: 100% fix, 4 Hz, zero gaps — but **single-point only, never RTK**, ~2 m 1σ,
ellipsoidal altitude.

## Setup

Installed on asaslabs (it had no SLAM software at all): `ros-humble-gtsam` 4.2.0,
`ros-humble-perception-pcl`, `pcl-tools`, `cloudcompare`, plus the ROS build
deps. LIO-SAM cloned at `08af3f3` and the local patch applied — it carries all
four modified files including both source hunks, so no hand-porting was needed.

Bags slimmed to `/ouster/points`, `/ouster/imu`, `/ouster/metadata`, `/gnss`,
`/imu/data`, `/filter/velocity`, `/tf_static`: **558 GB → 197 GB**, 45 minutes.
Message counts match the originals exactly. Run 1's 158 GB of dropped bloat
includes 42,293 depth frames already measured at 0.000% non-zero pixels outdoors.

## Parameter changes, and why each one matters

`params.yaml.commons` is kept beside the working file for comparison.

| Param | Commons | Hudson | Reason |
|---|---|---|---|
| `poseCovThreshold` | 25.0 | **0.0** | The gate reads `if (cov < thresh) return` — it *skips* GPS while covariance is below threshold. The node-0 prior starts at 1e8, so one factor lands, covariance collapses to ~1 m², and the gate closes forever. Stock LIO-SAM's GPS factor is a one-shot initialiser. |
| `gpsCovThreshold` | 2.0 | **25.0** | Measured GNSS variance is 2.05–12.1 m². At 2.0 every fix was rejected. |
| `z_tollerance` | 1.0 | **25.0** | An absolute clamp on map-frame z, not a rate limit. The Commons trajectory's 0.0–0.3 m z range was this clamp at 0.3, not a site property. |
| `useGpsElevation` | false | **true** | See below — this one was changed mid-run on evidence. |
| `savePCD` | true | **false** | The shutdown path writes ASCII: hours and GB. The `save_map` service writes binary. |
| lidar QoS | BEST_EFFORT/5 | **RELIABLE/20** | A 128-beam cloud is 6.29 MB, 4× Commons. BEST_EFFORT drops clouds silently under load; RELIABLE makes the player back-pressure instead. |
| `numberOfCores` | 6 | 16 | Sized for a Jetson. |
| `mappingProcessInterval` | 0.15 | 0.0 | Process every scan. |

## The z-drift finding

The first run was aborted 26% in. z had reached **−6.75 m after 244 m of travel
and was accelerating**:

```
bag t     40s    220s    270s    365s
SLAM z  -0.32   -1.82   -2.96   -6.75
```

Extrapolated to ~−28 m by the end of the kilometre. GNSS settled whether it was
real terrain:

```
travelled     0 m   alt -30.44      600 m   alt -30.28
            100 m   alt -28.44      800 m   alt -20.29
            200 m   alt -29.92     1000 m   alt -26.84
```

The esplanade is flat to about a metre over the first 600 m, so the −6.75 m was
drift, not grade.

The cause was `useGpsElevation: false`. With it false, `addGPSFactor` sets
`gps_z` to the *current SLAM z* with noise 0.01 — so nothing ever corrects
vertical drift. On this corridor (OS-0 with a p99 return distance of only
20–29 m) pitch is weakly observable, and the error integrates into z.

Changed to `true` and restarted. GNSS vertical σ is ~2.6 m, which is worse than
LiDAR *locally*, but a noisy bounded z beats an unbounded drift. Confirmed by
the trajectory trace after the change:

```
y = -56.7  z = 1.10      y = -145.4  z = 2.57
y = -103.1  z = 2.32     y = -204.6  z = 1.00
```

Bounded and oscillating within GNSS noise, and at ~100 m travelled SLAM's +2.32 m
matches GNSS's +2.00 m.

## The re-render, and why the LIO-SAM output is not the map

`GlobalMap.pcd` is a LOAM **feature** map, not a point cloud map.
`markOccludedPoints` discards most grazing-incidence ground returns and surf
features are pre-voxelised. The Commons map works out at ~3,521 points per
keyframe from raw scans carrying ~86,000 valid points — roughly 85% of the data
discarded.

So LIO-SAM is used for **poses only**, and a second pass replays the bag,
deskews each scan against the optimised trajectory (64 sub-intervals per scan),
transforms into the map frame, and accumulates at 0.1 m. That pass also writes
the range-image cache the dynamic-object removal needs, so it is paid for once
and used twice.

## Cleanup: designed, not hand-edited

A manual CloudCompare pass was suggested. The dominant defect is not parked cars
— it is **smeared trails of person-shaped blobs** the length of the corridor,
because at 0.7 m/s with keyframes every 0.5 m a pedestrian appears at a new
position in every keyframe. That is thousands of objects, and any hand-editing
has to be redone whenever a SLAM parameter changes.

**Visibility-based removal** uses the physics instead: if the sensor later
measured a longer range along the same ray, the point was not there. Two details
decide whether it works — the OS-0-128's beam elevation is *not* uniformly
spaced (the row table is calibrated empirically from real scans rather than
assumed), and iteration is over map tiles rather than keyframes.

Two free wins: the operator and vehicle form a fixed sensor-relative tube along
the whole trajectory and every other keyframe sees straight through it, so it
deletes itself; and the long stalls — which looked like waste — are the highest
confidence removals in the dataset, thousands of scans ray-casting the same
volume from one viewpoint.

**Statistical outlier removal is deliberately not used.** It erodes thin
structures — railings, bollards, lamp posts — which are exactly the vertical
features that make a corridor observable and that make the map look right.
Radius outlier removal does the same job without the density-gradient bias.

## Metric definition correction

An early crude estimate put the Commons ground-slab σ at 0.150 m, using a ±0.5 m
band around the global z mode. That band included non-ground structure. With a
proper definition — 2×2 m cells, 0.15 m slab above the local 5th-percentile
ground, median across 3,556 cells — Commons measures **0.036 m**. That is the
number to beat. The same pass shows the trimmed extent is 173×117 m against a
raw 242×176 m, confirming the outlier noise in that map.

## Traps hit and worth remembering

- **`save_map`'s `destination` is prepended with `$HOME`** and the code then does
  `rm -r` on the result. An absolute path produces the documented
  `/home/user/home/user/...` bug; `/` would be genuinely destructive.
- **`pgrep -f` matches the monitoring shell's own command line.** This caused a
  wait loop to exit instantly and fire `save_map` against an empty pose graph,
  killing `mapOptimization` with a `pcl::IOException`. It also produced false
  "still running" readings three separate times. Match on the executable path,
  or use a marker file.
- **A stale script instance's `trap cleanup EXIT` killed a later run's player**
  one second after launch. Editing a shell script while an instance is running
  makes bash resume at a stale byte offset.
- **`ros2 topic hz` on `/ouster/points` halves pipeline throughput** now that the
  topic is RELIABLE — an extra subscriber back-pressures a 6.29 MB stream.
  Playback went from 0.45× to 0.95× realtime once monitoring stopped touching it.
- `set -u` breaks `/opt/ros/humble/setup.bash`, which references unbound vars.

## Deliverables

Under `~/hudson/maps/` on asaslabs, each a complete Autoware map package
(`pointcloud_map.pcd`, decimated `pointcloud_map_view.pcd`, valid
`lanelet2_map.osm` stub, `map_projector_info.yaml`):

| | Contents |
|---|---|
| **M0** | Re-rendered from raw scans, GPS-anchored, no cleanup — the baseline |
| **M1** | M0 + visibility-based dynamic-object removal |
| **M2** | M0 + noise / water / outlier removal |
| **M3** | M1 then M2, georeferenced `LocalCartesian` — the one to localize against |

## Run 1 SLAM result

Completed 21:54, 1,808 keyframes over 1385 s. Validated against the GNSS track
in the same frozen ENU frame — no alignment fitted, since fitting one would hide
the very drift being measured.

```
trajectory length      1018.5 m        (GNSS path 1036.5 m)
end position    SLAM (-143.3, -1005.3)
                GNSS (-142.1, -1008.8)   -> 3.7 m apart after 1 km
2D residual vs GNSS    RMS 2.24 m   median 1.27   p95 4.35   max 7.02
z residual             RMS 1.48 m   median +0.08  min -6.68  max +2.74
residual TREND         +0.059 m per 100 m travelled
  by fifth of route    1.70  0.49  1.06  1.59  3.02 m
```

RMS 2.24 m sits squarely in the GNSS noise band, which is the right answer — a
figure well *below* it would mean the pose graph was overfitting GPS and
dragging the map around with the noise. The number that actually matters is the
trend: +0.059 m per 100 m is essentially flat, so the kilometre did not bow.
Compare against what the pre-fix run was heading for: −28 m of vertical drift.

## Re-render result

49 scans/s, 13,362 scans. The re-rendered cloud reaches **~37 M points** at 0.1 m
against the LOAM feature map's equivalent — roughly 5x, which is the gain
predicted from bypassing `markOccludedPoints` and the pre-voxelised surf
features.

## Run 1 results — the four maps

```
                          run1_M0    run1_M1    run1_M2    run1_M3   COMMONS(ref)
points                 23,728,043 21,083,593 23,533,277 20,884,229    7,497,016
extent x/y/z (m)      189x1041x17 190x1042x17 186x1040x16 187x1040x16  173x117x22
density pts/m^2             120.3      106.3      121.9      107.1        371.3
pts per 0.2 m voxel          4.50       4.34       4.54       4.38         5.96
GROUND SLAB SIGMA (m)       0.040      0.040      0.040      0.040        0.036
plane residual (m)          0.424      0.397      0.409      0.406        0.370
NN spacing (m)              0.061      0.061      0.061      0.061        0.039
z p1 / p99 (m)        -1.76/11.16 -1.71/11.30 -1.70/11.08 -1.63/11.20 -1.30/15.92
z full span (m)              86.5       86.5       23.2       23.2         63.1
```

**Ground sharpness 0.040 m against Commons' 0.036 m** — essentially equal, on a
route six times longer with roughly a seventh of the revisit factor. Density is
lower by design and by geometry (see the note above on why density is the wrong
comparison); what matters is that the surfaces are as crisp.

**The cleaned maps are markedly less noisy than the reference**: z full span
23.2 m for M2/M3 against Commons' 63.1 m. That is the outlier tail removed.

### Dynamic-object removal behaved correctly

2,644,450 points removed, **11.14%**, inside the 5–12% expected band. The height
profile is the check that it targeted the right thing:

```
removed  z: p5 -1.02  p25 0.33  p50 1.72  p75 3.91  p95 5.58
kept     z: p5 -0.84  p25 0.88  p50 3.32  p75 5.38  p95 8.72
```

Removed points cluster at 1.72 m median — pedestrian and vehicle height above a
ground plane near z = −1 — while kept points sit higher. It is not eating
façades or tall structure, which is the failure mode to watch for.

### Noise removal

```
corridor crop (>60 m)         -0        (0.00%)   redundant: the re-render
                                                  already caps range at 60 m
ground-relative z crop  -164,439        (0.69%)   this is what killed the
                                                  86.5 m -> 23.2 m z span
radius outlier (r=0.5)   -30,327        (0.13%)
```

## Acceptance test — it loads in Autoware

`verify_map_loads.sh` launches the real Autoware map component headless against
the finished package:

```
/map/pointcloud_map        published, width = 20,884,229   (all points)
/map/vector_map            loaded
/map/vector_map_marker     loaded
/map/map_projector_info    loaded
errors                     none
```

This is the requirement the job was aimed at: a complete map package that
Autoware RViz renders, exactly as it does the Brooklyn Commons map.

## Run 2 trajectory

Completed 22:35, 1,985 keyframes over 2033 s.

```
trajectory length      1141.5 m
start   SLAM (-123.1, -1018.5)   GNSS (-123.7, -1017.8)   -> 0.9 m
end     SLAM (  -2.5,    -7.1)   GNSS (   2.2,    -5.2)   -> 5.1 m
2D residual vs GNSS    RMS 2.00 m   median 1.04   p95 4.03   max 5.16
z residual             RMS 1.40 m   median +0.11
residual TREND         -0.006 m per 100 m travelled
```

Slightly *better* than run 1 (RMS 2.00 vs 2.24, trend −0.006 vs +0.059) despite
having 12.9% scan loss against run 1's 5.2% and being stationary 38.8% of the
time. The explanation is speed: run 2 averages 0.58 m/s against run 1's 0.78, so
it collects more scans per metre travelled. Worth remembering — for mapping,
slower is better, and a higher drop *rate* matters less than scans per metre.

## Run 2 maps

```
                          run2_M0    run2_M1    run2_M2    run2_M3   COMMONS(ref)
points                 23,513,311 20,786,302 23,328,382 20,601,023    7,497,016
density pts/m^2             108.8       95.4      109.8       96.4        371.3
GROUND SLAB SIGMA (m)       0.039      0.038      0.039      0.038        0.036
plane residual (m)          0.418      0.401      0.408      0.395        0.370
z full span (m)              74.9       74.9       17.9       17.9         63.1
```

Marginally sharper than run 1 (0.038 vs 0.040), consistent with its slower speed.

## The merge, and a corrected assumption

The first merge attempt **refused itself**, by the guard built into
`merge_sessions.py`: cross-session median 0.555 m but p95 3.396 m, which a single
rigid transform cannot fix and which would produce a doubled map.

Localising the disagreement showed most of it was an artefact:

```
N -1105..-1011   median 2.33   p95 10.08   <- run 2's unique excursion
N -1011..    23   median 0.21-0.95, p95 1.4-3.3
```

The bad segment is exactly where run 2 travelled 150 m that run 1 never visited,
so "nearest neighbour" is far because there is **no corresponding surface**, not
because of misalignment.

A piecewise-deformable correction (`deform_merge.py`) then measured the actual
offset field in 44 m slices along the corridor. It came out **tiny**:

```
dx within +/-0.04 m,  dy within +/-0.11 m,  dz within +/-0.20 m
```

and applying it barely moved the residual (median 0.555 -> 0.535). **The two
sessions were never misaligned.** The GPS-factor anchoring to a shared frozen ENU
origin had already put them in the same frame to a few centimetres.

So the p95 of 3.4 m is **surface-level disagreement**, not registration error:
opposite-direction traversals of a 3D scene see different faces of everything,
vegetation moves, and the scene genuinely changed over 3.5 hours.

**The plan's "cross-session p95 < 0.30 m" target was wrong** — it is not
achievable, or meaningful, for a reverse traversal of a treed public space. The
right test was whether merging degrades sharpness, and it does not.

## M4 — the production map

```
                     hudson_M4_merged   run1_M3    run2_M3   COMMONS(ref)
points                     34,097,859 20,884,229 20,601,023    7,497,016
extent (m)                191x1090x16 187x1040x16 192x1112x14   173x117x22
density pts/m^2                 163.9      107.1       96.4        371.3
GROUND SLAB SIGMA (m)           0.041      0.040      0.038        0.036
  ground cells measured        10,083      8,395      8,480        3,556
plane residual (m)              0.446      0.406      0.395        0.370
z full span (m)                  23.2       23.2       17.9         63.1
```

63% more points than either session, 53% more density, wider coverage — for a
sharpness cost of 0.001 m. That settles it: the merge is a clear win.

Verified loading in Autoware, publishing all 34,097,859 points with no errors.

## Final deliverables

Nine map packages under `asaslabs:~/hudson/maps/`, each complete
(`pointcloud_map.pcd`, decimated `pointcloud_map_view.pcd`, `lanelet2_map.osm`,
`map_projector_info.yaml`):

| Package | Points | Size | Notes |
|---|---|---|---|
| **`hudson_M4_merged`** | **34,097,859** | 573 MB | **the production map** |
| `run1_M0` … `run1_M3` | 20.9–23.7 M | 349–395 MB | run 1 ablation ladder |
| `run2_M0` … `run2_M3` | 20.6–23.5 M | 345–392 MB | run 2 ablation ladder |

To view: point Autoware at the package exactly as with the Commons map.

```bash
ros2 launch autoware_launch logging_simulator.launch.xml \
  map_path:=$HOME/hudson/maps/hudson_M4_merged \
  vehicle_model:=gokart_vehicle sensor_model:=gokart_sensor_kit \
  map:=true vehicle:=false localization:=false sensing:=false \
  system:=false perception:=false planning:=false control:=false \
  launch_api:=false rviz:=true
```

## The recommendation worth more than this whole build

**Turn on NTRIP for the next recording.** The MTi-680G does RTK, the client is
already vendored, and NYSNet CORS covers Manhattan free. Every accuracy limit
here traces to single-point GNSS: absolute position is ±2.5 m, and the two
sessions could only be tied together to GNSS precision. RTK takes that to
±0.03 m — roughly 100x — for one config file.


---

# Follow-up: gaps closed 2026-08-20

An audit against the planning-phase agreements found four things shipped short.

## 1. Lanelet2 was a stub, now generated

All nine packages shipped a 4-node stub — enough to stop `lanelet2_map_loader`
throwing (which would take `pointcloud_map_loader` with it, same container) but
not a lane. Replaced with `make_lanelet.py`, which resamples the SLAM trajectory
at 2 m, Savitzky-Golay smooths it, offsets +/-2 m for boundaries, and emits
chained lanelets:

```
run1 packages: 1020 nodes, 21 lanelets, 1015 m corridor, 4.0 m wide
run2 packages: 1144 nodes, 23 lanelets, 1116 m corridor, 4.0 m wide
```

Nodes carry BOTH `local_x`/`local_y` and real lat/lon, so the same file is valid
under `Local` and under `LocalCartesian`. Verified loading with no errors.

Regenerates in seconds when the SLAM changes. Hand-drawing in Vector Map Builder
is 2-4 hours per map and does not survive a re-render.

## 2. Tiled package built

`hudson_M4_merged_tiled/` — 238 tiles at 20 m, 546 MB, with
`pointcloud_map_metadata.yaml` in the format verified against
`autoware_map_loader/utils.cpp` (integer offsets, `x_resolution`/`y_resolution`;
max = min + resolution).

Kept as a separate package from the monolith on purpose: `pcd_paths_or_directory`
accepts either a file or a directory, and having both in one directory makes
which you get depend on what `pointcloud_map_file` happens to point at.

Verified loading with `pointcloud_map_file:=pointcloud_map`; the partial-load
services `/map/get_partial_pointcloud_map` and
`/map/get_differential_pointcloud_map` come up, which is what NDT actually calls.

## 3. M1b cross-session differencing — a NEGATIVE result

Built as agreed, and it does not work on this data. Worth recording precisely so
nobody tries it again.

```
run1: changed-and-dropped 11,446,807 (54.81%)
run2: changed-and-dropped 10,205,302 (49.54%)
```

It deletes half the map. The co-observation mask worked as designed — run 2's
unique excursion was correctly exempted (627,152 points) — but the premise fails
for a different reason.

Sensitivity sweep, run 1 against run 2:

```
match < 0.3 m  ->  66.6% flagged as "changed"
match < 0.5 m  ->  55.0%
match < 1.0 m  ->  35.5%
match < 1.5 m  ->  23.2%
match < 2.0 m  ->  14.7%
match < 3.0 m  ->   5.1%
```

**There is no operating point.** A parked car is ~2 m long, so a threshold of
2 m or more cannot detect one; but at 0.5 m — tight enough to detect a car — 55%
of the map is flagged. The cause is the reverse traversal: a surface scanned
from the north samples different faces than the same surface scanned from the
south, so "no counterpart within 0.5 m" overwhelmingly means "seen from the
other side", not "moved".

Cross-session differencing needs same-direction repeat passes. It is not
applicable to an out-and-back.

## 4. M0-single (GPS factors OFF) — what the GPS factors are worth

Same bag, same settings, GPS factors the only difference.

```
                        WITH GPS factors          WITHOUT
end position vs GNSS    3.7 m                     1,553 m
2D residual RMS         2.24 m                    880.47 m
residual trend          +0.059 m / 100 m          +153.1 m / 100 m
by fifth of route       1.7 0.5 1.1 1.6 3.0       136 432 746 1065 1392
z residual median       +0.08 m                   -25.58 m  (min -37.45)
trajectory length       1018.5 m                  1017.2 m
```

A ~400x improvement in RMS. Note the trajectory *length* is right in both cases
(1017 vs 1018 m) — what fails without GPS is heading. The path is the correct
shape but rotated away, which is the signature of yaw drift in a feature-poor
corridor. This is exactly the failure the OS-0's short effective range
(p99 = 20–29 m) sets you up for on an open waterfront.

Two things this validated:

- **The −28 m z-drift extrapolation was right.** When the first run was aborted
  at 244 m I projected ~−28 m by the end. The no-GPS baseline reached −25.6 m
  median, −37.45 m worst.
- **`z_tollerance` really is an absolute clamp.** In the ablation plot the
  no-GPS z drifts steadily and then flatlines at exactly −25 m — the clamp
  catching it at the value it was raised to. Had it been left at the original
  1.0, that flatline would have been at −1 m and the map would have looked
  plausibly flat while being completely wrong.

## The Ouster is mounted backward here too

Measured from the Hudson keyframes, same as at Commons:

```
run1: body yaw +87.72 deg,  travel  -90.53 deg  ->  difference -178.3 deg
run2: body yaw -26.45 deg,  travel +160.67 deg  ->  difference -172.9 deg
```

So `velocity_stub.py`'s signed-projection fix is required, not optional, for any
localization run against these maps. An unsigned speed pushes the EKF backward.

## Localization harness

`hudson_localize.sh` — the Commons harness, unchanged nodes, pointed at the
Hudson map. Two differences handled: `--scan-hz 10` (128 beams at 10 Hz rather
than 32 at 20), and the initial pose taken from the run's first keyframe rather
than the origin, since the Hudson map origin is the ENU point and the trajectory
starts a few metres away at a non-identity yaw.


## Localization against the Hudson map

`hudson_localize.sh`, run 1 replayed against `hudson_M4_merged`, scored with the
same harness used at Commons.

```
TIER 1 -- internal health
  13,340 NDT poses at 9.47 Hz        (input scan rate 9.48 Hz -> 100% publish)
  NVTL median 3.040    below the 2.3 gate: 0.00%
  iteration_num median 5.0           at cap 0.14%
  exe_time p99 3.62 ms
  init_to_result p99 0.471 m         MARGINAL

TIER 2 -- vs the LIO-SAM trajectory
  median 2D position error   0.079 m
  p95                        0.204 m
  max                        0.648 m
  p95 yaw error              0.427 deg
  time with error > 1.0 m    0.00 s
```

**7.9 cm median.** NDT published on every scan and never lost lock.

The MARGINAL is the same one as at Commons and has the same cause: the velocity
fed to the EKF is still derived from NDT's own pose output, so at sharp turns the
prediction lags. It is fixed by the Xsens twist source, which needs a recording
where the Xsens extrinsic has been calibrated.

### A flaw in the metrics script, found and corrected

`score_run.py` reported a path-length ratio of 1.109, which reads like a 11%
scale error. It is not — it compares path length between two trajectories at
different sampling densities, and per-scan jitter always inflates the denser one:

```
ground truth (1,808 keyframes)      1019.0 m
NDT, all 13,340 poses               1137.1 m   ratio 1.116
NDT resampled to keyframe times     1021.6 m   ratio 1.002   <- correct comparison
endpoint separation after 1 km      0.462 m
```

Scale is right to **0.2%**. The metric needs to resample to a common density
before comparing; as written it will flag a false scale error on any run.

### The self-reference caveat

Run 1's own scans contributed to `hudson_M4_merged`, and the Tier-2 ground truth
is run 1's own LIO-SAM trajectory, so this measures self-consistency rather than
independent accuracy. It is still a real test — NDT sees only a static voxel grid
and a 1,500-point downsample, never the factor graph — but the independent
version is run 2 localized against a map built ONLY from run 1. That is running.
