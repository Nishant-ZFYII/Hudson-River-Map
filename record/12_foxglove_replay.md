# Reviewing the recordings in Foxglove — 2026-08-21

Goal: watch the Hudson runs back — LiDAR, colour, depth, and the driven path —
rather than only inspecting the finished maps.

## Which tool, and why not RViz

Autoware ships RViz2 and it is already installed here, but it is a *live*
visualiser: no timeline scrubbing, the whole ROS graph has to be up, and panels
are set up by hand each time. For reviewing a recording, Foxglove wins for one
concrete reason — **the bags are already MCAP**, which is Foxglove's native
indexed format. It opens the file directly: no `ros2 bag play`, no pipeline,
and a scrubbable timeline.

Verified: every bag, source and derived, embeds full `ros2msg` schema
definitions for all channels (18 schemas in the source, 13 in the review bags,
none empty). Foxglove decodes them with no ROS installed.

Note Foxglove 3.0 is web-first (`app.foxglove.dev`). The desktop `.deb` still
exists and is the better choice for the 30-50 GB review bags. **"Open local
file(s)…" does not upload** — use it, not "Upload local file". The
`foxglove-wizard` quickstart uploads only its own bundled `drone.mcap` demo,
not project data.

## What was wrong with replaying the originals

The originals are 226 GB and 295 GB on the One Touch, which is a **spinning
HDD**. Sequential read is fine (204 MB/s measured, ~146 MB/s needed) but every
scrub is a random seek. On top of that:

- `/camera/color/image_raw` is **uncompressed rgb8**, 2.76 MB per frame at
  30 Hz — about 60% of the whole bag
- `/ouster/points` is 48 bytes per point, of which a review uses 16

## `build_review_bag.py`

Reads from the One Touch, writes to the NVMe. Originals are opened read-only
and never modified — they remain the archival copy.

| stream | original | review bag |
|---|---|---|
| `/ouster/points` | 48 B/pt, 6.29 MB/scan | 16 B/pt (x,y,z,intensity), 2.10 MB/scan, **native rate** |
| `/camera/color/image_raw` | rgb8 2.76 MB @ 30 Hz | JPEG q85 ~254 KB @ 10 Hz, as `/compressed` |
| `/camera/depth/image_raw` | 16UC1 800x600 @ 30 Hz | raw @ 5 Hz (run 1 only) |
| `/gnss` `/nmea` `/imu/data` `/filter/*` `/tf_static` | — | kept whole |
| 100 Hz IMU/status/temperature/pressure, camera IMUs | — | dropped |

The cloud stays **organised** (1024 x 128) so it still renders as a range image.

**This is a review artefact.** Dropping `t`, `ring`, `reflectivity` and `range`
makes it useless for deskewing, for the visibility-based dynamic removal, and
for any map build. Those need the originals.

## The path had to be synthesised — the recording cannot provide one

This is the part worth remembering. In the source bags:

- `/tf` carries only `world -> imu_link`
- `/gnss_pose` is **latitude/longitude/altitude stuffed into a Cartesian
  PoseStamped** — `(40.73, -74.01, -29.11)` is degrees, not metres
- `/tf_static` has only `os_sensor -> os_lidar` and `os_sensor -> os_imu`

So the vehicle-pose tree and the LiDAR tree are **disconnected**: there is no
`imu_link -> os_sensor` extrinsic anywhere, which is exactly the gap
`10_sept15_status.md` item 2 records. A 3D panel could therefore only ever show
an ego view with no trajectory.

Rather than invent a calibration, `--traj` republishes `/tf` as
`map -> os_sensor` interpolated from the **LIO-SAM optimised trajectory** — a
real metric map-frame pose, and the same solution the maps were built from
(LIO-SAM ran with `baselinkFrame: os_sensor` and identity extrinsics, so its
keyframe poses *are* the sensor pose in the map frame). It also emits `/path`
with the full route, republished every 5 s so it is on screen wherever you
scrub to. `map -> os_sensor -> os_lidar` then connects cloud and path.

One coverage caveat: the LIO-SAM trajectories are shorter than the bags they
came from — run 1 is 1,385 s of a 1,410 s bag, run 2 is 2,033 s of a 2,288 s
bag. Scans outside that window get no `/tf`, so at the start and end of run 2
(~255 s in total) the cloud has no map-frame pose and the 3D panel falls back
to an ego view. Expected, not a fault: SLAM needs motion to initialise, and the
runs begin and end stationary.

## Depth is mostly empty — but NOT dead

Only run 1 (`lot_run_1_20260814_075753`, entrance to Pier 25) has depth at all;
run 2 was recorded `--only lidar color gnss`.

Measured across the **whole** run, 7,048 frames at 5 Hz:

```
overall                  0.2905% non-zero pixels
best single frame       85,220 px = 17.75% coverage, at t+535 s
```

`04_failures_caught.md` records 0.000% and that is too harsh. Sampling only the
opening seconds reproduces it — the first 60 s really are all zero — but the
Astra 2 does return usable depth in places, presumably wherever something was
close enough to be in range. **Go to t+535 s to see it working.**

The lesson is about the measurement, not the sensor: a 60-second sample of a
23-minute run said "dead", and the full pass said "sparse but real". Neither
0.000% nor "unusable" survives contact with the whole recording.

## Artefacts

```
~/jetson_data/review_bags/
  run1_SAMPLE_60s/        60 s of run 1, every topic — for setting up the layout
  run1_review/            full run 1, with depth
  run2_review/            full run 2, no depth
  hudson_layout.json      5-panel Foxglove layout
```

Layout: 3D (cloud coloured by intensity + path) and a velocity plot on the
left; colour, depth and a GNSS map on OpenStreetMap tiles down the right.
Import via Layouts -> Import from file.

**Keep 3D decay time at 0.** Non-zero accumulates every scan in memory and is
the fastest way to make Foxglove unusable.

## Also corrected

`bags.md` recorded `lot_run_1_20260814_075753` as deleted. It is not — a full
226 GiB copy with colour *and* depth is on the One Touch at
`bags/Hudson Piers Data Collection/08152026/`. Confirmed readable 2026-08-21.
