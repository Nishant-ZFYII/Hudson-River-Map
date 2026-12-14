# Open issues

## 1. `net.core.rmem_max` has reverted — fix before the next recording

The machine rebooted on 2026-08-17. The live value is back to **8 MB**:

```
net.core.rmem_max = 8388608
```

`/etc/sysctl.d/60-ouster.conf` exists but contains `net.core.rmem_max=8388608`
— the old 8 MB value, not the 128 MB one that was applied by hand during the
session and never persisted.

Consequence: the Ouster SDK asks for 64 MB, the kernel grants 16 MB (capped at
`2 × rmem_max`), and the driver logs this on every launch:

```
Failed to set desired SO_RCVBUF size to 67108864. Actual was 16777216.
```

Fix:

```bash
echo 'net.core.rmem_max=134217728' | sudo tee /etc/sysctl.d/60-ouster.conf
sudo sysctl --system
sysctl net.core.rmem_max          # confirm 134217728
```

Then relaunch the LiDAR and confirm the warning is gone.

## 2. `lot_run_2` has not been verified

295 GB, 38.1 minutes, 5,010,177 messages, recorded 2026-08-14 11:37.
Metadata confirms 28 topics with colour present and depth correctly absent,
but the *content* has not been checked — no `t` field check, no dropped-scan
count, no GNSS fix rate.

```bash
~/tools/verify_bag.py ~/bags/lot_run_2_20260814_113703
```

It reads the entire bag, so allow time.

## 3. LiDAR scan drops — improved, not solved

Ranged 2–15% across runs, high variance. Established:

- **Not the disk.** NVMe measured 2.0 GB/s against a 172 MB/s load.
- **Not idle behaviour.** `UdpRcvbufErrors` was exactly 0 while the drivers ran
  without recording, and 3,391 during a 30 s recording.
- **CPU contention was a large part.** Pinning the recorder off cores 0–1 took
  a 40 s test from 15.8% to 2.3%. Now built into `record_all.sh`.
- **The SDK's hardcoded 1 MB socket buffer was the hidden cap.** Raised to
  64 MB and rebuilt.

With both fixes the LiDAR measured **9.96 Hz with one scan lost in 30 s** —
the best of the session. But a run before the socket fix still showed 14.5%
with 11,312 `UdpRcvbufErrors`, so the ceiling has not been fully characterised.
Re-measure after fixing issue 1.

Also worth knowing: `gnome-shell` was observed burning 95% of a core, driven by
AnyDesk capturing the screen. Closing the AnyDesk session returns that core to
the drivers.

## 4. Astra 2 depth is unusable outdoors

Not a bug and not fixable in software. Active IR, swamped by sunlight, and a
0.6–8 m range that cannot cross a lot. Use `--only lidar color gnss` outdoors.

If depth outdoors is genuinely needed, it requires different hardware — a
stereo camera or a longer-range ToF designed for sunlight.

## 5. CAN bus silent

Adapter healthy, loopback 4/4, bus silent at all 8 bitrates. The SPARK MAX
never reached the adapter. Out of scope by decision, but unresolved.

Related, not done: comparing against Devank's ESP32 code for limits, and the
ESP32 PR to arm status frames at boot.

## 6. LIO-SAM map has not been re-run

The pipeline is proven and the LiDAR now works, but a live map has not been
built since the sensor was fixed. This is the natural next step and the real
test of whether the recorded data is good.

## 7. RGB point cloud not reconstructed

`/camera/depth/image_raw`, `/camera/color/image_raw` and both `camera_info`
topics were recorded specifically so a coloured point cloud could be rebuilt
offline with `depth_image_proc`. Never done. Only applies to indoor bags,
since outdoor depth is blank.

Colouring the **LiDAR** points from the camera is a separate and harder job —
it needs extrinsic calibration between the two sensors, which has not been done.
