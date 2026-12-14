# Failures caught

## The point of all of it

Every one of these produced a recording that looked correct. Right message
counts, right rates, plausible file size, clean `ros2 bag info`. Each was
discovered only by inspecting the *content* of the messages.

## Sensor faults — silent data corruption

| # | Fault | What it looked like | What was actually true |
|---|---|---|---|
| 1 | `point_type:=xyzir` | Normal bag, correct rates | No per-point `t` field. Clouds could not be deskewed. **6,178 m of map drift in 93 s.** |
| 2 | Xsens `time_option: 0` | 100 Hz, correct gravity vector | Every header stamp at the Unix epoch. The MTi has no UTC without a GNSS fix, so the stream could not be aligned to anything. |
| 3 | Xsens device output config | All topics present and publishing | Accel, gyro and magnetometer **identically zero**. `/imu/data` ran at 284 Hz with `|accel| = 0.00`. |
| 4 | Astra 2 `enable_accel` / `enable_gyro` default false | IMU topic advertised | Never published a single message. |
| 5 | Astra 2 depth outdoors | 30 Hz, correct resolution and encoding | **0.000% non-zero pixels.** Sunlight saturates the IR receiver. |

All five are now checked automatically.

### Why each is dangerous
None of them throws an error. Fault 3 is the clearest case: a topic publishing
at *above* its nominal rate, carrying a valid message type, with every value
zero. Rate monitoring makes it look healthier than a working sensor.

## Infrastructure faults

| Fault | Symptom | Cause |
|---|---|---|
| QoS mismatch | `ros2 topic hz /ouster/points` reports nothing on a healthy sensor | Driver publishes BEST_EFFORT, `ros2 topic hz` subscribes RELIABLE, and Humble gives no flag to change it. Incompatible QoS pairs are silent. |
| Ouster socket buffer | 2–15% scan drops | SDK hardcoded `RCVBUF_SIZE = 1 MB` and set it via `setsockopt`, making `net.core.rmem_max` irrelevant. |
| CPU contention | 15.8% scan drops | The recorder was preempting the driver's UDP receive thread. |
| `ouster-link` losing `eno1` | 40 s CURL timeout, reads as a dead sensor | A NetworkManager shared connection claims the interface and assigns `10.42.0.1/24`. |
| `--start-offset` skips `/tf_static` | RViz: "Fixed Frame os_lidar does not exist" | `/tf_static` is recorded in the first seconds of the bag. Any non-zero start offset skips it. |

### CPU pinning — measured
Identical 30-topic sets, 40 s runs:

```
unpinned (all 12 cores)     15.8% of scans dropped
cores 8-11  (4 cores)       10.9%
cores 6-11  (6 cores)       11.5%
cores 4-11  (8 cores)        5.4% / 2.8%
cores 2-11 (10 cores)        2.3%   <- baked into record_all.sh
```

Reserving cores 0–1 guarantees the driver's receive thread somewhere to run.
Starving the recorder backfires — four cores is worse than ten. The disk was
never the constraint: NVMe measured 2.0 GB/s against a 172 MB/s load.

## Faults in the verification tooling itself

These matter because a checking tool that lies is worse than none.

| Fault | Effect | Fix |
|---|---|---|
| **Executor saturation** | preflight subscribed to `/ouster/points` (34 MB/s), colour (83 MB/s) and depth (29 MB/s) from one rclpy executor. It could not drain them; BEST_EFFORT dropped the excess. Reported **6.0 Hz on a LiDAR running at 10.0 Hz** — a false failure that blocked a recording on healthy hardware. | One sampling pass per high-bandwidth topic |
| **Discovery-lag inflation** | Rate computed first-arrival-to-last, so a late-matching subscription plus the publisher's initial burst reported **13.0 Hz on a 10 Hz sensor** — physically impossible | 1 s warm-up window, discarded before measuring |
| `GROUPS` collision | `GROUPS` is a bash built-in array. `--only gnss` was silently replaced by group IDs. | Renamed to `SENSOR_GROUPS` |
| Missing `~/bags` | `df` failed → `set -eo pipefail` killed the script silently between preflight and recording | `mkdir -p` before the check, `\|\| true` on the `df` |
| preflight/recorder disagreement | preflight checked `can` while the recorder had dropped it | Default group set resolved once, before both |
| False clock-skew alarm | `/ouster/points` at +221 ms flagged as "different clock" — it is genuine scan-assembly latency | Explicit epoch detection (>10 years) fatal; live-stream spread >2000 ms fatal, >500 ms warn |
| `verify_bag` on a LiDAR-less bag | Printed "BAG OK — deskewable, mappable" | Separate branch for the no-LiDAR case |
| `pkill -f os_driver` | Matched its own command line and killed the shell | `ps -eo pid,args \| grep "[o]uster_ros/lib"` |
| `kill` pattern matching log prefix | Killed nothing; the old driver kept the serial port; the new one died with "No MTi device found"; the **old** process was then measured and a working fix wrongly reported as broken | `grep "[x]sens_mti_node"` |

The last one is worth dwelling on: a bad process match caused a correct fix to
be reported as a failure. Always confirm what you killed actually died.
