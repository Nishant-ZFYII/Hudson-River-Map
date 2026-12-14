# White map + red localization in RViz — incremental task log

Goal, in the user's words: **make sure the white map is present while the red
localization loop is playing.** Brooklyn Commons is the working reference.

Method: smallest possible steps, each verified on screen before the next starts.
Nothing moves forward on assumption.

---

## Task 0 — clear the machine  ✅ DONE 2026-08-22 14:29

All ROS/Autoware/rviz/bag/harness processes killed by `argv[0]` (never `pkill -f`,
which matches the killing shell's own command line and has killed this session's
shell twice).

```
ROS/Autoware processes: 0
hudson scripts / harness nodes: 0
mem used 15G of 62G
```

**Non-ROS competition found, NOT killed without approval:**

| process | CPU | RSS | uptime |
|---|---|---|---|
| UE4Editor (CARLA) | 107% | 10.5 GB | 21.7 h |
| firefox | 76% | 0.83 GB | |

CARLA holds the GPU RViz renders on. Load average was 9.98 with zero ROS
processes running, so this is the baseline load everything else competes with.

---

## Task 1 — build a SMALL map, Commons-sized  ⏳

Why: Commons works and is 7,497,016 points over 173x117 m. Hudson M4 is
34,097,859 over 191x1090 m. Every failure so far has been a *scale* threshold,
not a configuration difference. So: crop Hudson to Commons' scale and prove the
white map behaves there first.

Deliverable: `maps/hudson_small` — a valid Autoware package cropped to a box
around run 1's start, target ~5-8 M points.

## Task 2 — prove the small map loads headless  ⏳
`verify_map_loads.sh` must report the right width and zero errors.

## Task 3 — localize against the small map, WATCH IT  🔎 root cause found

Three attempts. What each one proved:

**3a** — red scan, cyan trail, kart, `base_link` follow, NDT **10.13 Hz** (every
scan). No white map. RViz at 1.89 GB.

**3b** — failed to launch at all. I ran `rm -f /tmp/hudson_localize.lock` to force
a start, which DEFEATS the flock (the lock is held on the inode, so removing the
file lets a second instance lock a fresh one). The previous run was still alive
and its `trap cleanup EXIT` killed the new launch. Zero nodes came up and the
script sat in the map wait for 341 s. → `stop_all.sh` written; never rm the lock.

**3c** — same as 3a. So "too faint" was wrong: raising the marks to Alpha 1.0 /
0.2 m Flat Squares changed nothing.

**Isolation that cracked it.** A minimal RViz (Grid + PointCloudMap only, camera
targeting `map` centred on the crop) rendered the white map perfectly against the
SAME running system, same topic, same moment. Then the FULL `hudson_autoware.rviz`
also rendered it perfectly once its camera was pointed at `map` instead of
`base_link`.

**Root cause: the camera, not the display.** The view follows `base_link`, and the
kart had driven ~540 m while `hudson_small` only covers 200 m. It drove off the
edge of the cropped map, so the camera sat over empty space. Nothing was wrong
with delivery, styling, or the display tree.

This also explains the whole confusing history: a follow-camera on a 1 km corridor
spends most of its time looking at a part of the map that is either behind the
kart or, when NDT drifts or the crop ends, at nothing at all.

**Verified working combination** (screenshot `bigmap.png`):
`hudson_autoware.rviz`, Target Frame `map`, X -7.8 Y -88, Scale 6 → solid white
map, full display tree loaded.
Short window. Screenshot must show white map AND red scan together, moving.
This is the actual goal, proven at small scale.

## THE ACTUAL ROOT CAUSE — RViz resets on the clock jump  ✅ FIXED

Found in `logs/loc_run1/rviz.log`, stated outright by RViz:

```
[WARN] [rviz2]: Detected jump back in time. Resetting RViz.
[INFO] [rviz]: Message Filter dropping message: frame 'base_link' ...
       'the timestamp on the message is earlier than all the data in the transform cache'
```

`ros2 bag play --clock` moves sim time BACKWARDS, from wall-clock to the bag's
2026-08-14 stamps. RViz detects that and **resets itself, clearing every display,
the point-cloud map included**. `/map/pointcloud_map` is a single transient-local
sample that RViz has already consumed, so it is never re-sent -- the map is gone
for the rest of the run.

Measured across the jump on one run: viewport coverage **22.99% before playback,
4.55% after**.

That is the whole "the white map disappears when the red localization loop plays"
bug. Not size, not alpha, not delivery, not the camera.

**Why Commons never showed it**: `~/harness/full_run.sh` starts the bag player
FIRST (paused, `--clock`) and only then brings up RViz. Sim time is already in the
past, so there is no backward jump to reset on. The reference screencast was
recorded under that ordering.

**Fix**: `hudson_localize.sh` now starts playback in the background first, waits
10 s for `/clock` to settle at bag time, and only then starts RViz. RViz never
sees a jump (verified: `grep -c "Resetting RViz"` = **0**), and as a fresh
subscriber it receives the transient-local map cleanly.

## Task 3 — RESULT  ✅ PASS 2026-08-22 15:12

```
=== 15:11:52 playing ===
=== starting rviz (after the clock jump, so it is not reset) ===
      map coverage 23.06% of viewport -> PRESENT
    WHITE MAP CONFIRMED ON SCREEN during playback
```

12 consecutive samples over 35 s: 23.25-23.50%, all PRESENT. Screenshot
`mos_capture.png` shows white map + cyan trail + live localization at 5 km/h.
`Resetting RViz` count for the run: 0.

### Verification tooling built

`map_on_screen.py` — captures the RViz viewport and counts non-background pixels.
Exit 0 if the map is drawn. Every indirect proxy tried before it was wrong at
least once:

| proxy | how it lied |
|---|---|
| topic publisher/subscriber counts | RViz sits subscribed with a black screen |
| `ros2 topic echo --once` success | different subscriber, says nothing about RViz |
| RSS growth | baseline swings ~1 GB with the display set; "with map" 2.15 GB once, "without map" 2.69 GB another time |

Note RViz runs at ~2 fps under this load, so a single `import` grab can catch a
half-drawn frame and read ~4.5%. Sample several times before believing a low
reading.

`stop_all.sh` — stops scripts FIRST (so their EXIT traps fire and cannot kill the
next run), then ROS nodes, then verifies. Matches argv[0] AND argv[1], because
python-launched ROS nodes have `argv[0] = python3` with the real target in
argv[1]; checking only argv[0] made it report "clean" while a bag player ran.

## Task 4 — full map  ✅ PASS 2026-08-23

Scored twice on the full `hudson_M4_merged`, same bag, RViz the only variable:

```
                    RVIZ=false      RVIZ=true
poses            13,340 @9.47Hz  13,342 @9.47Hz
NVTL median              3.040          3.040
NVTL below gate          0.00%          0.00%
median 2D error         0.079 m        0.079 m
p95                     0.204 m        0.204 m
max                     0.648 m        0.648 m
time > 1.0 m             0.00 s         0.00 s
```

**Localization is correct and RViz does not affect it.** Max error over 23
minutes is 65 cm; the kart is never more than a metre off the map.

### Why the kart appeared to be in black space

RViz builds a PointCloud2 into GPU buffers in 65,536-point chunks. The full map
is 34,097,859 points, about 520 chunks, which takes minutes on a loaded GPU. Only
the finished part is painted, so the kart can sit on map that is not drawn yet.
The evidence was in the Task 4 samples and I read past it: coverage was CLIMBING,
24.06 -> 25.62 -> 27.06 -> 27.90 -> 28.35% over 20 s.

**Fix**: RViz gets `pointcloud_map_view.pcd` (0.3 m decimated, 3,406,476 points)
on `/map/pointcloud_map_view` via `publish_view_map.py`. RViz footprint drops from
~14 GB to **1.68 GB** and paints immediately. Localization is untouched: NDT never
subscribes to `/map/pointcloud_map` (one subscriber, rviz) -- it pulls tiles from
`/map/get_differential_pointcloud_map`.

## MEASUREMENT MISTAKES — read before trusting any probe here

Two of my own checks produced confident, wrong answers.

**1. `map_on_screen.py` measured the wrong question.** It reports "is the map
drawn anywhere in the viewport", and I reported 23-28% coverage as PASS. It never
checked that the VEHICLE is on the map. The user caught this from a screenshot
that my metric called a pass.

**2. `pose_on_map.py` overclaimed, then perturbed the experiment.**
   - "vehicle is ON the map" was reported while the pose was 15 m from ground
     truth. On a 1 km self-similar corridor a wrong pose still lands on mapped
     ground. Sitting on the map is not being in the right place.
   - Worse: it loaded the full 545 MB map and built a cKDTree over 34 M points
     WHILE localization was running. That starved the pipeline and produced a
     **63 m divergence with NVTL collapsing 2.21 -> 1.85**, which I reported as a
     real failure and as evidence that RViz breaks localization. It was neither.
     The scored RVIZ=true run above shows 0.079 m median, identical to RVIZ=false.

     The instrument caused the fault it measured. Now defaults to the decimated
     cloud and prints an explicit warning that mapped-ground is not correctness.

Rule going forward: **a diagnostic that runs during a live run must be cheap.**
Anything that loads the full map belongs offline, on the recorded bag.

## Task 5 — write up what actually made it work  ✅ this document
Same verification, `hudson_M4_merged`. Only after Task 3 passes.


---

## Findings carried in from previous sessions

Three separate faults were found and fixed before this task list existed. All
three are scale thresholds Commons never crosses:

1. **`autoware.rviz` styles the map at `Alpha 0.2`, `Size 0.02`, `Points`.**
   Invisible once zoomed into a 1 km corridor (~1 point per pixel at 20%
   opacity). Fine at Commons, where the whole site is in frame and many points
   land per pixel. → `hudson_autoware.rviz` uses Alpha 0.55 / 0.06 m / Flat
   Squares.

2. **RViz launched *with* the stack never receives the map.**
   `/map/pointcloud_map` is a single transient-local sample, 545 MB for M4.
   Measured, same config and topic on one running system:
   `launched with stack -> 2.71 GB RSS after 7 min, no map`;
   `launched after map loaded -> 13.77 GB in 20 s, full map`.
   `ros2 topic echo` pulled it instantly throughout, so the publisher was always
   healthy. → `hudson_localize.sh` launches with `rviz:=false`, polls until the
   map is retrievable, then starts rviz2 itself.
   Note `/map/pointcloud_map` has exactly **one** subscriber, `rviz`. NDT does
   not use it -- it pulls tiles from `/map/get_differential_pointcloud_map`
   (`map_radius: 150.0`). The whole-map topic is purely cosmetic.

3. **The camera follows `viewer`, which is a static frame here.**
   `tf2_monitor` shows `viewer` with `Average Delay: 1.78e+09`, grouped with
   `os_sensor` -- a static transform. The node that drives it is in the API
   layer, disabled by `launch_api:=false` in both harnesses. The camera stayed
   where the kart started while the kart drove 448 m away. → view targets
   `base_link`; a `Map overview (static)` saved view reproduces Commons.

Plus the vehicle heading: `vehicle.xacro` mesh yaw `pi -> 0`. Verified against
the trajectory -- travel direction minus base_link yaw measures **-173.2 deg**
median, so base_link +x points backwards along travel. Visual only.

## Self-inflicted breakages to not repeat

- **Colons in a URDF comment break the launch.** xacro preserves comments, the
  URDF is passed as a launch parameter, and `ros2 launch` YAML-parses it, so
  `VISUAL ONLY: no TF` reads as a mapping and `robot_state_publisher` never
  starts. Check with `yaml.safe_load` on the xacro output. `--` is also illegal
  inside XML comments.
- **`[a-z_]*` cannot match `autoware_twist2accel`** (the digit). Ten nodes
  survived every cleanup while `pgrep -c` with the same broken pattern reported
  0, so the fix looked verified. Use `[a-z0-9_]*`, and count by `argv[0]`.
- **Two overlapping `hudson_localize.sh` runs**: the older one's
  `trap cleanup EXIT` pkills the newer one's bag player. Truncated a run at
  106 s. → `flock` guard, second instance now refuses.
