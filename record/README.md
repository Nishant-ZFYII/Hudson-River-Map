# Go-kart sensor bring-up — session record

Covers **2026-08-13 → 2026-08-19**. Sensor bring-up on the Jetson AGX Orin
(Autoware Universe, ROS 2 Humble, JetPack 6 / L4T R36.5), then localization
bring-up on the `asaslabs` workstation.

This folder is deliberately outside every git repo on the machine. Nothing in
here is committed, added or pushed.

## What happened, in one paragraph

Four sensors were brought up and verified end to end: an Ouster OS-0-128
LiDAR, an Orbbec Astra 2 depth camera, a Xsens MTi-680G GNSS/INS, and a
Waveshare USB-CAN adapter. **Four separate faults were found that each produced
a bag which looked perfectly healthy and was in fact unusable.** Three tools
were written to catch that class of failure automatically before and after
every recording. Two field recordings were made; the second, `lot_run_2`, is
38 minutes of validated data and is the one to work from.

## Read in this order

| File | What's in it |
|---|---|
| [01_system_state.md](01_system_state.md) | Hardware, network, package changes |
| [02_changes_made.md](02_changes_made.md) | Every file and setting changed, and why |
| [03_tools_built.md](03_tools_built.md) | The four tools and what each one checks |
| [04_failures_caught.md](04_failures_caught.md) | The silent-corruption failures — the important one |
| [05_how_to_record.md](05_how_to_record.md) | Startup procedure, terminal by terminal |
| [06_open_issues.md](06_open_issues.md) | What is still unresolved |
| [bags.md](bags.md) | Recorded data inventory |
| [07_localization_bringup.md](07_localization_bringup.md) | **2026-08-19** — layer 1, Autoware localization on `asaslabs` |
| [08_hudson_map_build.md](08_hudson_map_build.md) | **2026-08-19** — Hudson River Piers map build (separate project) |
| [09_hudson_handoff.md](09_hudson_handoff.md) | Brief for continuing the Hudson work on `asaslabs` |
| [10_sept15_status.md](10_sept15_status.md) | **START HERE for the Sep 15 demo — status, blockers, next action** |
| [11_graded_voxel_and_node_leak.md](11_graded_voxel_and_node_leak.md) | **2026-08-20** — graded-voxel sharpness fix, and the orphaned-node leak that silently corrupted runs |
| [12_foxglove_replay.md](12_foxglove_replay.md) | **2026-08-21** — reviewing the recordings in Foxglove; why the path had to be synthesised |
| [16_gaussian_splat.md](16_gaussian_splat.md) | The Gaussian-splat reconstruction: method, pipeline, deliverables |
| [17_instrumentation_spec.md](17_instrumentation_spec.md) | What every run records, and the figures built from it |
| [18_ablations.md](18_ablations.md) | **2026-12** — the full ablation campaign in the order it happened, wrong turns included |
| [19_prelaunch_audit.md](19_prelaunch_audit.md) | Pre-campaign audit of the trainer and the experiment harness |
| [20_findings.md](20_findings.md) | **START HERE for the splat work** — every finding organised by what it means, with the errors corrected in flight |
| `snapshots/` | Verbatim copies of the tools and edited configs |

## The single most important thing here

A rosbag can pass `ros2 bag info` with correct message counts, correct rates
and a plausible file size, and still be worthless. It happened on 2026-07-31:
the point clouds had no per-point timestamps, so they could not be
motion-compensated, and the map drifted 6,178 m in 93 seconds. Nothing about
the bag revealed this until map-build time, hours later, when re-recording was
no longer possible.

Every check in `preflight.py` and `verify_bag.py` exists because of a specific
failure of that shape. Do not skip them, and do not leave a test site without
running `verify_bag.py`.

## Immediate to-do — Sep 15 demo

See [10_sept15_status.md](10_sept15_status.md) for the full picture. In order:

1. **Measure the kart.** `vehicle_info.param.yaml` is byte-identical to Autoware's
   sample Lexus. Two hours, unblocks layers 2–4.
2. **Retest CAN with the ESP32 powered.** The Aug 14 "silent bus" result is
   consistent with the ESP32 being off; the SPARK MAX only responds to a heartbeat.
3. **Brake actuator fail-direction** — datasheet lookup, still unanswered.
4. **Confirm Brooklyn Commons site access.**
5. **Verify `lot_run_2`** — 295 GB, never content-checked.

Layer 1 (localization) is done: 3.5 cm median over the full run.
