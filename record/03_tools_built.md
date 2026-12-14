# Tools

All in `~/tools/`, all executable. Copies in `snapshots/`.

## `preflight.py` — the gate

Checks stream **content**, not just presence. Run before every recording;
`record_all.sh` runs it automatically and refuses to record if it fails.

```bash
~/tools/preflight.py                          # everything
~/tools/preflight.py --only lidar color gnss  # a subset
~/tools/preflight.py --duration 8             # sample longer
```

What it checks per stream:

- **`/ouster/points`** — publishing, ≥8 Hz, has a per-point `t` field, has
  `ring`, correct cloud dimensions. The `t` check is the one that matters
  most; without it the bag cannot be deskewed and nothing can recover it later.
- **IMUs** — publishing, ≥80 Hz, `|accel| ≈ 9.8` at rest. Catches a sensor
  that publishes zeros.
- **Images** — publishing, ≥25 Hz, and **not blank**. Catches the Astra 2
  depth failure.
- **Vector3Stamped streams** — non-zero magnitude, no NaN. Catches the Xsens
  output-config failure.
- **`/gnss`** — reported as a warning, never fatal. No fix indoors is expected.
- **Clock alignment** — arrival minus header stamp across all streams.
  Epoch-era stamps (>10 years lag) are fatal; a live spread over 2000 ms is
  fatal, over 500 ms warns.

Two design points that came from real failures:

**QoS is read off the graph, not assumed.** The publisher's actual profile is
looked up and matched. This is what makes it work where `ros2 topic hz`
silently returns nothing.

**High-bandwidth topics are sampled one at a time.** A single rclpy executor
cannot drain point clouds and two image streams at once; it drops the excess
silently and under-reports the rate. One pass per heavy topic, each preceded
by a 1 s warm-up that is discarded. Takes ~20 s instead of 5 s — worth it.

## `record_all.sh` — the recorder

```bash
~/tools/record_all.sh --name lot_run_3 --only lidar color gnss
~/tools/record_all.sh --skip-preflight        # bench tests only
```

Groups: `lidar`, `depth`, `color`, `gnss`, `can`. Default is
`lidar depth gnss`.

- `color` is the same camera and IMU as `depth`, minus the two depth topics —
  for outdoor work where depth returns nothing.
- `/camera/depth/points` is deliberately never recorded: 397k points at 30 Hz
  (~140 MB/s) and fully reconstructable from `depth/image_raw` plus
  `camera_info`. Recording it would roughly triple bag size for no information.

Built in: preflight gate, disk-space check with a minutes-remaining readout,
mcap storage, a 512 MB write cache, `nice -n 10`, `taskset -c 2-11`, and an
automatic `verify_bag.py` run on stop.

**Ctrl-C once to stop.** rosbag2 writes `metadata.yaml` on clean shutdown;
`kill -9` leaves a bag `ros2 bag info` cannot open. Verified by test: SIGINT to
the process group flushes the cache, writes metadata, exits 0, and the script
continues to the verification step.

## `verify_bag.py` — post-hoc check

```bash
~/tools/verify_bag.py ~/bags/<bag_name>
```

Reads the recorded data back off disk. Checks the `t` field, `ring`, cloud
shape, dropped-scan percentage, IMU present and out-rating the LiDAR, header
stamps sampled for epoch-era values, and GNSS fix rate.

**Run this before leaving a test site**, while re-recording is still an option.

## `watch_hw.sh` — live presence

1 Hz monitor of the LiDAR carrier, ToF USB, `/dev/usbcan` and the Xsens
by-id entry. For catching a cable that falls out.

## `~/lidar_replay.rviz` — replay preset

```bash
DISPLAY=:1 rviz2 -d ~/lidar_replay.rviz
```

Fixed Frame `os_lidar`, Reliability **Best Effort**, intensity colouring, 10 m
ground grid, 45 m orbit view. Both of the first two are required; see
`02_changes_made.md`.
