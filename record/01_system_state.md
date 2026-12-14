# System state

## Sensors

| Sensor | Identity | Interface | Status |
|---|---|---|---|
| Ouster OS-0-128 | sn `122342000250`, fw 2.5.2 | Ethernet `eno1` → `172.17.1.56` | Working, 10.0 Hz |
| Orbbec Astra 2 | sn `AARH73P000Y`, fw 2.8.20 | USB 3.0 (Bus 002) | Colour working; **depth unusable outdoors** |
| Xsens MTi-680G-8A1G6 | device `0080005046`, fw 1.12.0 | USB serial `/dev/ttyUSB1` | Working, 100 Hz, GNSS fix |
| Waveshare USB-CAN-A | — | `/dev/usbcan` | Adapter fine, **bus silent** |

### Ouster OS-0-128
Runs at `1024x10`, profile `RNG19_RFL8_SIG16_NIR16`. Health read straight off
the sensor's HTTP API on 2026-08-14:

```
internal_temperature 56 °C   input 23.0 V / 768 mA
active alerts: 0   operating_mode: NORMAL
```

Measured over 30 s: **9.96 Hz, one scan missing**. Publishes BEST_EFFORT.

### Orbbec Astra 2
Colour 1280×720 rgb8 @ 30 Hz — fine. IMU `/camera/gyro_accel/sample` @ 100 Hz
— fine, but only if the driver is launched with `enable_accel:=true
enable_gyro:=true`.

Depth 800×600 16UC1 @ 30 Hz — **returns nothing outdoors**. Measured
2026-08-14 11:17 EDT in an open lot: `0.000% non-zero pixels` across every
sampled frame. The Astra 2 measures range by projecting infrared; direct
summer sunlight saturates the receiver, and its usable range is only about
0.6–8 m, which cannot cross a parking lot regardless of light. This is a
property of the sensor, not a misconfiguration.

Needs `/etc/udev/rules.d/99-obsensor-libusb.rules` for non-root USB access.

### Xsens MTi-680G
Emits the full MTData2 set at 100 Hz: `/imu/data`, `/imu/acceleration`,
`/imu/angular_velocity`, `/imu/mag`, the `/filter/*` outputs, `/gnss` at 4 Hz
and raw `/nmea`.

GNSS quality measured outdoors:

```
18 satellites   HDOP 0.8   fix quality 1 (standard GPS, no RTK)
covariance 2.5 → 4.56 m²  ≈ 1.6–2.1 m horizontal
```

Clock verified against three independent sources agreeing within 100 ms —
device UTC, host clock and the raw NMEA sentence.

Two gotchas worth remembering:
- `/gnss` altitude is **ellipsoidal**, not sea level. Add the geoid separation
  (about −34.4 m locally) or read altitude from `/nmea` instead.
- `/imu/time_ref` is the device's free-running SampleTimeFine counter, not a
  wall clock. Interpreting it as a Unix timestamp yields a 1970 date. That is
  correct behaviour, not a fault.

### CAN
Adapter present and healthy — loopback passed 4/4. The bus itself was silent
at all 8 bitrates; the SPARK MAX never reached the adapter. Declared out of
scope: "there is nothing to record from the can."

The constraint on this subsystem stands: **read encoder position from the CAN
bus only. No code that commands the REV BLDC motor.**

## Network

```
eno1          172.17.1.10/16   profile "ouster-link"   (LiDAR link, 1000 Mb/s)
wlP1p1s0      hotspot / nyu
tailscale0    100.110.202.2
```

`ouster-link` is a manual-IP profile on `eno1` carrying both `169.254.33.10/16`
and `172.17.1.10/16`. **It loses the interface to a NetworkManager shared
connection reasonably often**, leaving `eno1` on `10.42.0.1/24` — at which
point the Jetson has no address on the sensor's subnet and the driver fails
with a 40-second CURL timeout that reads like a dead sensor. Check first:

```bash
ip -br addr show eno1        # want 172.17.1.10/16
sudo nmcli con up ouster-link
```

Saved WiFi profiles: `nyu`, `Mojy’x iPhone ` (note the trailing space and the
U+2019 apostrophe — quote it or use the UUID), `iPhone Vj`, `HAHAHAHAHAHA`.

## Package changes

Installed via apt:
- `ros-humble-backward-ros` — `orbbec_camera` would not configure without it
- `ros-humble-image-publisher` — same
- `ros-humble-mavros-msgs`

Removed via apt:
- `libnvidia-gl-525`, `libnvidia-common-535`

The removal needs explaining. apt was in a broken state; `apt --fix-broken
install` would have pulled in desktop dGPU drivers (`libnvidia-gl-535`,
`gl-580`, `kernel-common-580`, `firmware-580`) that shadow JetPack's
`nvidia-l4t-3d-core` and break GPU acceleration on a Jetson. Simulating it
first is what caught this. The transitional stub was removed instead — seven
paths, all bare directories, no reverse dependencies — which also unstuck 14
packages sitting in dpkg `iU` state.

Cloned into `~/ros2_ws/src/`:
- `Xsens_MTi_ROS_Driver_and_Ntrip_Client` (ros2 branch, official Xsens repo)
