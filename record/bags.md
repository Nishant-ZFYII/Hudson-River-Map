# Recorded data

## `lot_run_2_20260814_113703` — the one to work from

```
location   ~/bags/lot_run_2_20260814_113703/
size       295 GB
duration   2287.9 s  (38.1 min)
started    2026-08-14 11:37:04
messages   5,010,177
topics     28
```

Recorded with `--only lidar color gnss` after the Astra 2 depth stream was
found to be blank outdoors. Colour present, depth correctly absent.

Contents by sensor:

| | Topics |
|---|---|
| LiDAR | `/ouster/points`, `/ouster/metadata` |
| IMU 1 — LiDAR | `/ouster/imu` @ 100 Hz |
| IMU 2 — camera | `/camera/gyro_accel/sample` @ 100 Hz, plus both `imu_info` calibrations |
| IMU 3 — Xsens | `/imu/data`, `/imu/acceleration`, `/imu/angular_velocity`, `/imu/mag` @ 100 Hz |
| GNSS | `/gnss` @ 4 Hz, `/gnss_pose`, `/nmea`, `/filter/*` @ 100 Hz |
| Camera | `/camera/color/image_raw` 1280×720 @ 30 Hz, `/camera/color/camera_info` |
| Frames | `/tf`, `/tf_static` |

**Not yet verified.** See `06_open_issues.md` item 2.

## `lot_run_1_20260814_075753` — deleted from the Jetson, SURVIVES on the One Touch

242 GB, 1409.9 s, 30 topics. Fully verified and passed:

```
per-point 't' present — deskew will work
'ring' present
cloud shape: 1024 x 128
scans: 13,362 recorded, ~736 dropped (5.2%), median interval 100.0 ms
header stamps valid across 26 stamped topics
GNSS: 5,639/5,639 messages carried a real fix (100%)
BAG OK — deskewable, mappable
```

Deleted from the Jetson to free space, but **a full copy is on the One Touch**
at `bags/Hudson Piers Data Collection/08152026/lot_run_1_20260814_075753/`
(226 GiB, colour + depth present). Confirmed readable 2026-08-21. The 30 s
browser replay built from it survives and is self-contained:

https://claude.ai/code/artifact/9041f55c-807e-4e5c-b5e8-c83f1ff1d808

That window (t+355 s, 1.19 m/s with 0.35 rad/s of turning) was chosen by
scanning `/filter/velocity` across the whole run for the liveliest stretch.

## `lot_run_1_20260814_074252` — deleted

67.9 s / 11.71 GB test bag. Verified and passed. Used to establish the
172.5 MB/s data rate figure and to confirm all four sensors were healthy
together before the long runs.

Analysis from it worth keeping:

```
GNSS   328/328 fixes, 18 satellites, HDOP 0.8, ~2 m accuracy
motion Xsens filter 0.355 m/s median vs GNSS steps 0.32 m/s
       — two independent sensors agreeing to within 10%
clocks 20 of 22 stamped topics within 1.7 ms of each other
```

The clock figure is the useful one: it demonstrates the streams are genuinely
alignable offline. `/camera/color/image_raw` at +74 ms and `/ouster/points` at
+220 ms are pipeline latency, not skew — both had low jitter.

## Disk

```
/dev/nvme0n1p1   456G total   357G free at last check
```

At ~145 MB/s (no depth) that is about 40 minutes of recording headroom.
`record_all.sh` prints the figure at startup.
