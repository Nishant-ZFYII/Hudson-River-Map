# Recording procedure

Bags land in **`~/bags/`**, one directory per run, named `<name>_<timestamp>`.
Override with `BAG_ROOT=/media/... ~/tools/record_all.sh ...`.

## Before anything

```bash
ip -br addr show eno1        # want 172.17.1.10/16, NOT 10.42.0.1
sudo nmcli con up ouster-link   # if it is wrong
sysctl net.core.rmem_max     # want 134217728 — see 06_open_issues.md
```

## Every terminal starts with

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

## Terminal 1 — LiDAR (leave running)

```bash
ros2 launch ouster_ros sensor.launch.xml \
  sensor_hostname:=172.17.1.56 \
  lidar_mode:=1024x10 \
  point_type:=original \
  "proc_mask:=IMU|PCL" \
  timestamp_mode:=TIME_FROM_ROS_TIME \
  pub_static_tf:=true \
  viz:=false
```

Takes about 20 s and then goes quiet — silence here means it is working, it
does not log per scan. **Wait a further 30 s before running preflight**;
sampled too early it reads ~6 Hz while still filling its first frames.

**`point_type:=original` is mandatory.** It is what supplies the per-point `t`
field. Without it the bag cannot be deskewed. Not fixable after recording.

## Terminal 2 — camera (leave running)

```bash
ros2 launch orbbec_camera astra2.launch.py \
  enable_accel:=true enable_gyro:=true enable_sync_output_accel_gyro:=true
```

**Both enable flags are mandatory.** Without them the IMU topic is advertised
and never publishes.

## Terminal 3 — GNSS/IMU (leave running)

```bash
ros2 launch xsens_mti_ros2_driver xsens_mti_node.launch.py
```

## Terminal 4 — record

Outdoors (depth returns nothing, colour kept):

```bash
~/tools/record_all.sh --name lot_run_3 --only lidar color gnss
```

Indoors (depth works):

```bash
~/tools/record_all.sh --name bench_1 --only lidar depth gnss
```

Preflight runs first and takes ~25 s — four passes, not a hang. **Ctrl-C once**
to stop, then let it finish; it flushes a 512 MB cache and then verifies the
bag. A second Ctrl-C during the flush loses the tail.

## After every run, before leaving

```bash
~/tools/verify_bag.py ~/bags/<bag_name>
```

## Capacity

| Configuration | Rate | On 357 GB |
|---|---|---|
| LiDAR + colour + depth + GNSS | 172.5 MB/s | ~34 min |
| LiDAR + colour + GNSS (no depth) | ~145 MB/s | ~40 min |
| With compressed colour instead of raw | ~97 MB/s | ~61 min |

Compressed colour is `/camera/color/image_raw/compressed`, 6.8 MB/s against
82.9 MB/s raw. Depth must stay raw — it is a measurement, not a picture.

## Replaying a bag in RViz

```bash
# Terminal A — required if using --start-offset, which skips /tf_static
ros2 run tf2_ros static_transform_publisher \
  --frame-id map --child-frame-id os_lidar --x 0 --y 0 --z 0

# Terminal B
DISPLAY=:1 rviz2 -d ~/lidar_replay.rviz

# Terminal C
ros2 bag play ~/bags/<bag> --topics /ouster/points --start-offset 355 --loop
```

`-r 5` plays at five times speed. Drop `--start-offset` to play from the
beginning, in which case Terminal A is unnecessary if `/tf_static` is included
in `--topics`.
