# 15 — LiDAR→camera extrinsic, solved target-free

Date: 2026-12-08
Outcome: **the extrinsic that never existed on this vehicle is now solved and
visually validated**, which unblocks colourising the map.

Result: `~/hudson/present/extrinsic_solved.json`
Convention: `p_cam = R_cam_lidar @ (p_lidar - t_cam_in_lidar)`
Frames: `os_lidar` → `camera_color_optical_frame`
Translation: **(-0.1809, -0.0144, -0.0289) m** — camera ~18 cm from the LiDAR origin.

---

## 1. What was actually missing (and what was not)

The project believed it was blocked on "calibration". Three separate things were
conflated. Only the third was real.

| | status |
|---|---|
| camera intrinsics | **were never missing.** `/camera/color/camera_info` carries fx=835.1669 fy=835.2072 cx=639.3729 cy=363.1763, 1280x720, plumb_bob D=[0.113033, -0.324241, -0.000173, -0.000237, 0.250058], HFOV 74.9 deg |
| RGBD depth | **unusable.** run 1 records `/camera/depth/image_raw` (42,293 msgs) but every pixel is zero; run 2 does not record the topic at all. Astra 2 is structured light and this was shot in August daylight. The sibling rig measured 714/714 zero independently. |
| LiDAR→camera extrinsic | **genuinely absent.** `/tf_static` on both Hudson runs leaves the camera tree and the LiDAR tree disconnected — `camera_link` is a root with no edge to `os_sensor`. |

A "calibration" reported as finished on 2026-12-07 was a `base_link->camera_link`
pose fitted from ground optical flow on the **go-kart as of 2026-11-29** — a
different rig, a different date, no LiDAR used, and x/y stipulated rather than
fitted. It cannot colourise this cloud. Do not reuse it.

### The August attempt was invalid, not merely weak
`calib_lidar_cam.py` optimised with `FX = FY = 1791.4` (COLMAP-fitted, ~39 deg
FOV) against a true 835.17 (74.9 deg) — a 2.14x error. It was fitting a
geometrically impossible camera, so `extrinsic_lc.json` (nmi 1.056 vs seed
1.005) is meaningless. `extrinsic.json` is a failed alignment, `"usable": false`,
8.71 m median residual. **Discard both.**

---

## 2. This rig is NOT the kart rig

From Hudson `/tf_static` (both runs identical):

```
os_sensor -> os_lidar : xyz (0, 0, +0.03618)  quat (0,0,1,0)   # 180 deg yaw + 36.18 mm
os_sensor -> os_imu   : xyz (+0.00625, -0.01178, +0.00764)  identity rotation
camera_color_frame -> camera_color_optical_frame : quat (-0.5,+0.5,-0.5,+0.5)
camera_link -> camera_depth_frame : identity
```

The `lidar_to_sensor_transform` (180 deg + ~36 mm z) **is present here**, where on
the kart that edge is identity. There is no `base_link` or `sensor_kit_base_link`
at all. Recorded cloud `frame_id` is `os_lidar`.

---

## 3. What made the solve work

Three changes from the failed attempts, in order of importance.

**(a) Single scans, not the accumulated map.** The first attempt projected
`GlobalMap.pcd` using a trajectory pose interpolated to the image stamp —
stacking map occlusion leakage, pose error and interpolation error on top of the
unknown. Scan and image from the same instant (pairs synced to <=30 ms, typically
<10 ms) leave the rigid extrinsic as the *only* unknown. No map, no poses.

**(b) The Ouster `ambient` channel.** The organised 128x1024 cloud carries
`range`, `reflectivity`, `ambient` and `ring`. `ambient` is passive near-infrared
and is **photographic** — people, tree branches, railings and benches are all
legible in it. This is what makes target-free work possible at all.

**(c) Structure, not brightness.** NMI between ambient and camera luma peaked at
66 deg with a margin of 0.0017 over second place — noise. The reason is physical:
**NIR and visible are anti-correlated over vegetation**, and this scene is mostly
trees. Switching to edge alignment (Levinson-Thrun: edge points found in the
sensor's own grid, hence extrinsic-independent, scored by camera gradient
magnitude underneath them) produced a clean peak.

### Numbers
- 360 deg azimuth sweep, edge-scored: **peak at exactly 180.0 deg**, which matches
  the `os_sensor->os_lidar` 180 deg yaw independently.
- Coarse-to-fine Powell refine (gradient blur 15 -> 9 -> 5): score
  **1.0507 -> 1.7986**, a 71% gain. Contrast with the failed runs where the score
  never moved off the seed.
- Final correction from seed: rotvec **(8.03, 0.16, -0.77) deg** — essentially an
  8 deg pitch — plus the 18 cm translation.

### Validation
Projected silhouette points land on real boundaries: the pergola's horizontal
beams and the red life-ring (pair 003), a pedestrian, an orange bollard and the
step edges (pair 009). Before refinement they sat beside those objects.

**This is not metrology-grade.** There is no target and no reprojection error
against known correspondences. It is good enough to colourise; it is not a
substitute for a checkerboard calibration if one is ever needed.

---

## 4. Tooling (all ROS-free; ROS 2 is no longer installed)

`rerender.py` and `mapio.py` import `rosbag2_py` at module scope and cannot be
imported. Replacements live in `~/hudson/present/`:

- `calib_io.py` — pose loader (`transformations.pcd`), binary PCD reader,
  pinhole+plumb_bob projection, candidate mountings. Holds the authoritative
  intrinsics.
- `extract_pairs2.py` — organised scan/image pairs sampled across the whole run.
- `azimuth_sweep2.py` — `sensor_edges()` + 360 deg bearing search.
- `calib_refine.py` — coarse-to-fine 6-DOF solve.
- `render_edges.py`, `render_solved.py`, `scan_probe.py` — visual validation.

### Gotchas
- **`python3 -I` hides site-packages** — `mcap` and `cv2` vanish under it.
- CDR alignment is measured from the **start of the message body** (after the
  4-byte encapsulation header), not the absolute buffer offset. Getting this
  wrong decodes `frame_id` and resolution correctly and then returns garbage for
  everything after the first string.
- In `awk`, `printf "%d"` truncates at INT32_MAX; use `%.0f` for byte counts.
- Sampling a contiguous block of pairs from the start of a bag gives N views of
  one scene and cannot constrain 6 DOF. Spread the windows across the run.

---

## 5. Open

- Colourise `GlobalMap.pcd` with this extrinsic and publish to the viewer.
- **Timing:** the sibling rig measured the colour stream's header stamp running
  ~98 ms BEHIND its transform (median 0.098 s, range 0.086-0.130) — driver/USB
  latency. Not yet measured on this rig. It does not affect the extrinsic solve
  (scan and image are paired within 10 ms of each other) but it WILL smear colour
  backwards along travel when accumulating across the run with trajectory poses.
  Measure it, or sweep it as a parameter, before colourising the full map.
- DBA-Fusion remains the agreed fallback. Note `visual_only` in that codebase is
  **not** pure-visual: both branches call `VisualIMUAlignment`, which is what
  recovers metric scale, so it needs real IMU. The sentinel-IMU workaround in
  `demo_visual_hudson.py` cannot work — `init_IMU` appends at the sentinel's
  1e18 stamp and the next real stamp then raises `"may not happen"`.
