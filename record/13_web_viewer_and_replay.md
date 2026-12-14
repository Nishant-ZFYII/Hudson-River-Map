# Web viewer and dual-pane replay

2026-08-25.

## What exists now

**`present/web/`** — a git repo, committed, *not pushed*. Static site for GitHub
Pages: `index.html` (three.js), six `hudson_NN.glb` tiles, `manifest.json`.
18,904,552 points, ~50 MB per tile, 302 MB of tiles. `hudson.glb` is a lighter
single-file build (3,988,637 pts, 64 MB) kept only for third-party viewers that
take one GLB URL.

**`present/potree/site/`** — Potree octree of the *full* 102,686,809 points in a
647 MB streaming octree (BROTLI). Indexed in 27 s by PotreeConverter. Higher
fidelity than the GLB, but slower to first paint, which is why the GLB is the
one being published.

**`present/hudson_replay.rviz` + `present/replay_qos.yaml`** — RViz layout with
the camera beside the LiDAR, for screen recording.

## Things that cost time, so they do not have to again

**The camera is not in `slim/`.** `~/hudson/slim/run{1,2}` were slimmed for SLAM
and carry only LiDAR/IMU/GNSS. The camera lives in
`~/jetson_data/review_bags/run{1,2}_review` (mcap), which also carry
`/ouster/points`, `/imu/data`, `/gnss`, `/tf` and `/tf_static` — everything, in
one bag. `run1_review` additionally has `/camera/depth/image_raw`.

**`/tf_static` needs a QoS override to replay.** `ros2 bag play` offers it
volatile; every TF listener subscribes transient_local. Without
`--qos-profile-overrides-path present/replay_qos.yaml` the static
`os_sensor->os_lidar` never arrives, the cloud cannot resolve into `map`, and
RViz shows an empty 3D view while logging an incompatible-QoS warning. With the
override the warning count is 0.

**The camera intrinsics were wrong everywhere they were guessed.**
`/camera/color/camera_info` carries fx=835.17 fy=835.21 cx=639.37 cy=363.18 at
1280x720, plumb_bob distortion [0.11303, -0.32424, -0.00017, -0.00024, 0.25006].
`present/calib_lidar_cam.py` had FX=FY=1791.4 fitted by COLMAP — 2.1x too long,
i.e. a 39 deg horizontal FOV assumed for a ~75 deg lens. That is a large part of
why the NMI calibration converged on a solution projecting 0.1% of the frame and
why the SfM reconstruction was degenerate. Anything revisiting camera/LiDAR
colouring should start from camera_info, not from SfM.

**`tf_static` still has no camera frame** — only `os_sensor->os_lidar` and
`os_sensor->os_imu`. The camera->LiDAR extrinsic remains unmeasured. With correct
intrinsics it is now a solvable problem rather than a hopeless one, but it is
still unsolved.

**Potree 1.8 does not expose `THREE` globally.** It bundles three.js. A page that
does `new THREE.Vector3(...)` next to a Potree viewer throws
`ReferenceError: THREE is not defined`. Use Potree's own view API
(`view.setView([eye],[target],ms)`, `view.lookAt(x,y,z)`) instead.

**`pkill -f <pattern>` keeps killing the calling shell.** Any pattern that also
appears in the shell's own command line matches it; this cost three shells in one
session (exit 144). Use `scratchpad/procs.py`, which walks `/proc` and excludes
the caller's own ancestor chain, or `stop_all.sh`.

## Verified, not assumed

- All six tiles parse under three.js `GLTFLoader` in node; summed point count
  equals `manifest.json` exactly (18,904,552).
- The GLB is hand-written (no exporter dependency): POSITION float32 VEC3,
  COLOR_0 uint8-normalised VEC4, primitive mode 0 (POINTS), Y-up axis swap and
  median-centred at export.
- `RangeHTTPServer` serves 206 partial content, which Potree requires; Python's
  stock `http.server` does not and will not work for the octree.

## Point distribution, for anyone re-picking a decimation grade

Share of the 102.7 M source by horizontal distance from the driven path:
0-4 m 77.3% | 4-8 m 14.8% | 8-15 m 5.6% | 15-25 m 2.2% | >25 m 0.2%.
The near band is the entire budget; coarsening the far field buys almost nothing.
