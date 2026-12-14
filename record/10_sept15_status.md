# Sept 15 Brooklyn Commons demo — status and next steps

The working document for the demo. Hudson River Piers is a **separate project**
and has moved to `asaslabs`; see `09_hudson_handoff.md`. Nothing below depends on it.

**Days remaining: 26** (2026-08-20 → 2026-09-15). Go/no-go was set for **Sep 8**.

---

## Where the four layers stand

| Layer | State |
|---|---|
| **1. Localization** | **Validated.** 3.5 cm median error over the full 18-minute Commons run. |
| **2. Path planning** | Not started. Stock Autoware should work once layers 1 and 3 are solid. |
| **3. Actuation** | **Not started, and the critical path.** No float in the schedule. |
| **4. ESP32 feedback** | Not started. Depends on 3. |

## Layer 1 is done — the evidence

Full 18-minute window, `hudson`-independent, scored against LIO-SAM ground truth
in the same frame:

```
TIER 1
  20,808 NDT poses at 19.21 Hz     = exactly the input scan rate, nothing dropped
  NVTL median 3.122                 0.00% below the 2.3 gate
  iteration_num median 4.0          exe_time p99 2.98 ms
  init_to_result p99 0.555 m        MARGINAL

TIER 2  (vs LIO-SAM trajectory, 20,788 compared poses)
  median 2D position error  0.035 m
  p95                       0.097 m
  max                       0.744 m
  p95 yaw error             0.295 deg
  time with error > 1.0 m   0.00 s
```

**Localization was never the hiccup.** The blocker was a sign convention: the
Ouster is mounted 180 deg from the direction of travel, and `vehicle_interface_stub.py`
computed velocity as `math.hypot(dx, dy)` — always positive. That told the EKF
the kart was moving forward while it moved backward, so every prediction was
wrong by twice the speed. Fixing it to a signed projection onto the current
heading took NVTL from 1.77 to 3.11 and the scan-publish rate from 8% to 100%.

**The 180 deg mounting is now confirmed from two independent datasets** — Commons
(travel −176.5 deg against yaw 0) and Hudson (−178.3 and −172.9 deg). It still
wants a physical check before the kart drives under power.

The one MARGINAL is the circular velocity: the EKF's twist still comes from
differentiating NDT's own output. It needs an independent source. `/filter/twist`
from the Xsens exists in the August recordings but its extrinsic to the LiDAR has
never been calibrated — `tf_static` has no transform from `imu_link` at all.

---

## The blockers, in priority order

### 1. Measure the kart — 2 hours, blocks everything downstream

`gokart_vehicle_description/config/vehicle_info.param.yaml` is **byte-identical to
Autoware's `sample_vehicle_launch`** — a Lexus RX450h. Every geometric parameter
planning and control consume is wrong:

```
wheel_base 2.79 m   wheel_radius 0.383 m   wheel_tread 1.64 m
vehicle_height 2.5 m   front/rear_overhang 1.0 / 1.1 m   max_steer_angle 0.70 rad
```

That is why RViz renders a full-size car on a walkway. Also
`vehicle_interface_stub.py:28` hardcodes `WHEELBASE = 1.29`, disagreeing with the
param file by 2.2x, and neither number was ever measured.

Needed: wheelbase, track, wheel radius, overhangs, height, and steering angle at
full lock both directions. Cheapest high-value item in the whole plan.

### 2. Sensor extrinsics are placeholders

`sensor_kit_calibration.yaml` has exactly one entry, `os_lidar`, and combined with
`sensors_calibration.yaml` puts the LiDAR **3.40 m above `base_link`**. Camera,
Xsens and GNSS have no frames at all.

The localization harness sidesteps this by labelling clouds `base_link` directly
(making the transform identity by construction), which is valid because the map
was built in the LiDAR frame. That trick does **not** carry to planning or control
— those need `base_link` at the physical control reference, on the ground.

### 3. CAN is silent — blocks steering feedback

Aug 14 sweep found nothing at any of 8 bitrates, adapter healthy (loopback 4/4).
But `QUESTION_FOR_REV.md` records 0x2E/0x2F frames arriving at 1 Mbps during
earlier work, and notes the SPARK MAX flags byte only goes `0x80` → `0xA0` when an
FRC heartbeat is present. **A listen-only sweep with the ESP32 unpowered would
look exactly like the Aug 14 result.** Retest with the ESP32 running and the Xbox
controller connected before treating this as hardware failure. The Jetson also has
two native `mttcan` controllers, `can0`/`can1`, both STOPPED and never tried.

Standing constraint: **CAN is read-only.** The Jetson never constructs or sends a
motor command. This rules out Jetson-as-CAN-master independently of schedule.

### 4. ESP32 actuation gateway — hardest item, zero float

Architecture: ESP32 stays the actuation gateway, Jetson sends high-level intent
(target steering angle, target speed, brake %) over a new serial link, ESP32
arbitrates AUTO vs MANUAL. Needs sign-off from whoever owns the firmware.

Non-negotiable with it: ramped/interlocked mode handoff (a naive switch snaps the
steering), a comms-loss watchdog, a tagged known-good firmware rollback, and
`planning_simulator` validation **after** the geometry is fixed — a simulator
running Lexus geometry will happily validate a controller that cannot drive the kart.

### 5. Hardware kill switch — must exist before first ground contact

Relay or contactor in the main motor power line, physical button, zero software in
the loop. A GPIO e-stop is defeated by a firmware hang or brown-out. Parts have
lead time, so it belongs in this week's ordering even though it is needed later.

### 6. Brake actuator fail-direction — still unanswered

Datasheet lookup, no software dependency, and the whole comms-loss safety story
rests on it. Open since the first roadmap.

---

## Also open

- **`lot_run_2` was never content-verified.** 295 GB, 38 min. Metadata checked,
  content not. `~/tools/verify_bag.py` exists for exactly this. Note the bag also
  survives on the One Touch drive at
  `bags/Hudson Piers Data Collection/08152026/`.
- **Site access for Brooklyn Commons** — permission, permit, insurance. Never
  confirmed.
- **LiDAR scan drops 13–26%** on the August recordings, clustered and worsening
  within a run (all gaps exact multiples of 100 ms, so whole scans dropped at
  driver/disk level). Fixed causes so far: SDK socket buffer 1 MB → 64 MB, recorder
  CPU-pinned off cores 0–1, `net.core.rmem_max` persisted at 128 MB. Ceiling not
  fully characterised.
- **`eagleye` and `rtklib_ros_bridge` should be cut** from the Sep 15 path. Both
  are cloned and never built, and both duplicate what the MTi-680G does onboard —
  it already reports `filter_mode: 3` and publishes a fused pose. RTCM is handled
  by the driver's own NTRIP client, which is already built.
- **Astra 2 depth is unusable outdoors** — measured 0.000% non-zero pixels. Colour
  only; use `--only lidar color gnss`.

---

## Recommended next action

**Measure the kart.** Two hours, unblocks control tuning, collision checking,
steering calibration and simulator validation, and it is the only item on this
list that costs nothing but time. Everything in layers 2–4 is being designed
against a Lexus until it is done.

Then, in parallel: retest CAN with the ESP32 powered (one hour, settles whether
steering feedback exists at all), and get the brake datasheet answer.

## The recommendation that outlives this deadline

**Turn on NTRIP for the next recording.** The MTi-680G does RTK, the client is
vendored at `~/ros2_ws/src/Xsens_MTi_ROS_Driver_and_Ntrip_Client`, and NYSNet CORS
covers Manhattan free. Every absolute-accuracy limit in this project traces to
single-point GNSS at ~2 m. RTK takes that to ~3 cm for one config file.

---

## Where things live

| | |
|---|---|
| Localization harness | `asaslabs:~/harness/` — `1_play.sh` … `4_record.sh`, `score_run.py` |
| Commons map | `asaslabs:~/maps/brooklyn-commons-map/` |
| Built Autoware | `asaslabs:~/autoware/autoware` (NOT `~/Buggy/Autoware-Buggy`, which is the repo and was never compiled) |
| Recording tools | Jetson `~/tools/` — `preflight.py`, `record_all.sh`, `verify_bag.py`, `watch_hw.sh` |
| Updated roadmap | `roadmap_v2.html` in this folder, and the published artifact |
| Full localization history | `07_localization_bringup.md` |
