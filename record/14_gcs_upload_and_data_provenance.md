# 14 — GCS upload of the HRP runs, and what the data actually is

Date: 2026-11-13 → 2026-11-16
Outcome: **520.01 GiB (558.4 GB) of original HRP survey data uploaded and verified**
to `gs://asas-poc-data/HRP/Hudson Piers Data Collection/08152026/`.

---

## 1. Final manifest

| Object | Bytes | Size | crc32c | md5 |
|---|---|---|---|---|
| `lot_run_1_20260814_075753/lot_run_1_20260814_075753_0.mcap` | 242,223,239,037 | 225.59 GiB | `OAaJ3A==` | `tTXhK2hWZpooV9ffysd2pQ==` |
| `lot_run_1_20260814_075753/metadata.yaml` | 15,820 | — | `SXoy2Q==` | `8KmLcfgJnSd2bzLYA3hcnw==` |
| `lot_run_2_20260814_113703/lot_run_2_20260814_113703_0.mcap` | 316,134,153,851 | 294.42 GiB | `uFXsfA==` | `5vNbboZ19XT/yzy8NlIkIA==` |
| `lot_run_2_20260814_113703/metadata.yaml` | 14,831 | — | `kyjeeA==` | `1dRKluEFPBxK9uqmMKosBw==` |
| **total** | **558,357,423,539** | **520.01 GiB** | | |

Uploads were single-stream (`component_count` empty), so both CRC32C **and** MD5
are stored. Integrity rests on `check_hashes=if_fast_else_fail`: gcloud computed
each file's full CRC32C before sending and GCS validated server-side at
finalization. Byte sizes were additionally compared local-vs-remote. The two
`metadata.yaml` MD5s were verified independently and matched exactly.

Deliberately **excluded**: the two aborted starts
`lot_run_1_20260814_073800` (23 GB) and `lot_run_1_20260814_074252` (14 GB).

---

## 2. Data provenance — the originals are not what we had been working from

This was the most consequential finding. Three versions of the same two runs exist,
and **only the Seagate originals are a superset.** Same duration (1409.9 s for run 1),
identical `/ouster/points` counts (13,362), but very different content:

| | topics | messages | `/ouster/points` | cameras |
|---|---|---|---|---|
| **original** (Seagate) | **30** | **3,173,356** | 6144 KB/scan | `image_raw` 42,304 **uncompressed** + depth 42,293 |
| `~/jetson_data/review_bags/` | 17 | 1,060,194 | 2048 KB/scan (⅓ res) | `compressed` 14,055 + depth 7,048 |
| `~/hudson/slim/` | 7 | 441,768 | 6144 KB/scan | none |

Topics present only in the originals: `/imu/mag`, `/imu/acceleration`,
`/imu/angular_velocity`, `/imu/utctime`, `/imu/time_ref`, `/pressure`,
`/temperature`, `/gnss_pose`, `/status`, `/camera/gyro_accel/sample`,
`/camera/gyro/imu_info`, `/camera/accel/imu_info`, `/camera/depth/camera_info`.

Only things unique to the derivatives: `review_bags` has
`/camera/color/image_raw/compressed` (re-encoded from `image_raw`) and `/path`
(35 MB of SLAM output). Nothing in `slim/` is unique.

**Implication:** `slim/` (196 GB) and `review_bags/` (82 GB) are redundant copies
of a lossy subset. Uploading the 520 GiB originals delivered strictly more data
than both exports combined. Note also that `slim/` is *larger* than
`review_bags/` despite having fewer topics — both are uncompressed; `slim` keeps
full-resolution LiDAR while `review` downsampled it.

Also excluded as non-HRP: `~/jetson_data/maps/` (105 GB) is Brooklyn Commons,
outdoor1, outdoorzigzag, `map_20hz_*`, LOAM — other sites.

---

## 3. Why the browser upload could never work

Firefox was given a 125.6 GB file via the GCS console. Post-mortem while it was
still "not responding":

- `StreamTrans #46` thread holding **16.2 GB RSS** — the console uploader buffers
  the object in the browser heap
- network TX **0.013 MB/s**; longest-lived socket had sent **13.59 MB total, ever**
- Google sockets idle **19–37 minutes** (`lastsnd` in `ss -tni`)
- Firefox disk reads **0.00 MB** over 15 s — not even reading the file
- process state `S`, not `D` — alive, but with nothing to send

Not an OOM (42 GB free, zero swap). The upload had been dead ~20 minutes. It had
managed only the two 15 KB `metadata.yaml` files. **Browser upload is unusable at
this file size; use `gcloud storage`.**

---

## 4. Seagate One Touch (0bc2:20ae) — recurring enumeration failure

Failed to produce a block device twice, including after a reboot, while working
fine on Windows. State when broken:

- present on the USB bus at 5000 Mb/s, version 3.20, port 2-7
- `usb-storage` bound, interface class 08 **proto=50 (BOT)** → the UAS quirk in
  `/etc/modprobe.d/seagate-quirks.conf`
  (`options usb-storage quirks=0bc2:2344:u,0bc2:20ae:u`) **is** taking effect
- SCSI target `4:0:0:0` created, state `running`, driver `sd` bound
- **but no block device**: no `/sys/block/sd*`, no `/dev/sd*`, udisks blind to it

So enumeration reaches the SCSI layer and then `sd` fails to produce a disk.
Both times, **a physical unplug/replug fixed it** — after which it mounts exfat
rw and reads at **201–204 MB/s**. Root cause still unknown; USB3 LPM remains the
untested hypothesis (`usbcore.quirks=0bc2:20ae:k` on the kernel cmdline).

**Operationally: if `~/hudson` work needs the drive and it is absent, replug it
before debugging anything else.**

---

## 5. The 16-hour freeze, and how the resume saved it

Run 1 completed 2026-11-14 08:07. Run 2 was 68.2% uploaded when the machine froze
hard at ~11:40 (`last -x` shows the tmux panes as `crash` after 15h54m/16h02m).
`/var/crash` empty, kernel log for that boot gone — **cause undetermined.**
Sustained USB reading is a suspect, not a finding.

Recovery worked because GCS resumable sessions live **7 days** and gcloud keeps a
tracker at `~/.config/gcloud/surface_data/storage/tracker_files/`. Querying the
session directly:

```
curl -X PUT -H "Authorization: Bearer $TOKEN" \
     -H "Content-Length: 0" -H "Content-Range: bytes */316134153851" "$SESSION_URI"
→ HTTP/2 308
  range: bytes=0-215583293439      # 200.78 GiB already held
```

Resume took **1h 18m** instead of re-sending 294 GiB (4.6 h).

**Two traps:**
1. The tracker is keyed on the **source path**. Staging the file to the NVMe
   first — which was the plan to get the flaky USB enclosure off the critical
   path — would have silently started from zero and discarded 200 GiB.
2. Never delete the tracker files mid-job.

---

## 6. Tooling

- `~/hudson/upload_hrp.sh` — resume-aware uploader. Computes remaining bytes
  per file (complete in bucket → 0; live resumable session → `total − held`;
  else full size), retries 3× with 60 s backoff, then verifies every object's
  byte size against local.
- `~/hudson/upload_progress.sh` — progress bar from interface TX counters,
  with rate, average and ETA, scaled to the remaining bytes.
- Log: `~/hudson/record/gcs_upload.log`

### Gotchas worth remembering

- **Never pipe `gcloud storage` through `tee`** — it suppresses its progress
  display on a non-TTY. This cost a whole false-start debugging cycle.
- the uploading Google account lacks `storage.buckets.get`. Consequences: the console bucket
  browser looks empty (it enumerates per-project); `buckets describe` fails; and
  gcloud's parallel-composite-upload compatibility probe errors noisily. Set
  `parallel_composite_upload_enabled=False` explicitly — no speed is lost, since
  a single stream already saturates this uplink.
- The `HRP` prefix has **no trailing space**. The `%20` in the console URL was a
  stray copied space; building it into a path creates a second, wrong folder.
- `gcloud auth login` expires and **cannot re-prompt from a non-interactive
  shell** — a long unattended job can die on reauth. Resume handles it.
- The ~24 min/file "stall" at the start of each upload is the CRC32C pass:
  reads at disk speed (222 MB/s) with ~0 network. Not a hang.
- Measured uplink: **134–174 Mbit/s (~19 MB/s)** over wifi; `enp130s0` has no
  cable. USB read 201–204 MB/s, so the network is always the bottleneck.
- In `awk`, `printf "%d"` **truncates at INT32_MAX** — byte counts above 2.1 GB
  print as `2147483647`. Use `%.0f`. (`du -sb` and `stat` are both fine.)
