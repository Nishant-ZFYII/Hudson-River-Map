# Every change made

Verbatim copies of each edited file are in `snapshots/`.

## 1. Xsens driver parameters

`~/ros2_ws/src/Xsens_MTi_ROS_Driver_and_Ntrip_Client/src/xsens_mti_ros2_driver/param/xsens_mti_node.yaml`
(backup at `~/xsens_mti_node.yaml.bak`)

| Key | Was | Now | Why |
|---|---|---|---|
| `time_option` | 0 | **2** | 0 uses the device clock. The MTi has no UTC until it gets a GNSS fix, so every header stamp came out at the Unix epoch — the stream could not be aligned to the LiDAR at all. 2 uses the host clock. |
| `ublox_platform` | 0 | **4** | Automotive dynamics model for the internal u-blox receiver. |
| `enable_deviceConfig` | false | true → **false** | Flipped to true once to flash the device's output configuration, then set back. Leaving it true rewrites flash on every launch. |

The `enable_deviceConfig` flash write is what made the device emit
acceleration, rate-of-turn and magnetometer data at all. Before it, those
topics published at full rate with **identically zero values**.

## 2. Ouster SDK socket buffer

`~/ros2_ws/src/ouster-ros/ouster-ros/ouster-sdk/ouster_sensor/src/client.cpp:84`

```c
// LOCAL CHANGE 2026-08-13 (was 1024 * 1024 = 1 MB).
// The driver calls setsockopt(SO_RCVBUF, RCVBUF_SIZE) unconditionally, so this
// constant — not net.core.rmem_max — is what actually bounds the receive buffer.
const int RCVBUF_SIZE = 64 * 1024 * 1024;
```

This mattered because raising `net.core.rmem_max` alone did nothing. The SDK
sets the buffer size explicitly, so the kernel maximum was never the binding
constraint — the hardcoded 1 MB was. `ouster_ros` was rebuilt after the edit
(1 min 11 s).

The kernel still clamps the grant to `2 × rmem_max`. With `rmem_max` at 8 MB
the driver logs this on every launch:

```
Failed to set desired SO_RCVBUF size to 67108864. Actual was 16777216.
```

## 3. Kernel socket buffer

```bash
sudo sysctl -w net.core.rmem_max=134217728
```

**This has reverted.** `/etc/sysctl.d/60-ouster.conf` on disk contains
`net.core.rmem_max=8388608`, and the machine has since rebooted, so the live
value is back to 8 MB. See `06_open_issues.md`.

## 4. udev rule for the Astra 2

`/etc/udev/rules.d/99-obsensor-libusb.rules` — grants non-root libusb access
and creates `/dev/Astra_2` at mode 0666. Without it the driver cannot open the
camera.

## 5. RViz configuration

`~/lidar_replay.rviz` — new. Point cloud replay preset. Two settings in it are
not optional:

- **Fixed Frame `os_lidar`**
- **Reliability Policy `Best Effort`** — the recorded topic was offered
  BEST_EFFORT, and RViz's `System Default` resolves to *Reliable*. A reliable
  subscriber silently receives nothing from a best-effort publisher: no error,
  no points, no explanation.

## 6. Tools

All new, in `~/tools/`. See `03_tools_built.md`.

- `preflight.py` — pre-recording gate
- `record_all.sh` — recorder, refuses to run unless preflight passes
- `verify_bag.py` — post-hoc bag verification
- `watch_hw.sh` — 1 Hz live hardware presence monitor

## 7. Documentation

- `~/RECORDING.md` — quick reference kept at home directory level
- this folder
