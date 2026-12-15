# Hudson River Park Esplanade — true-colour map

**Live: https://nishant-zfyii.github.io/Hudson-River-Map/**

A walkable 3D point cloud of 1.1 km of the Hudson River Park esplanade, surveyed by
ASAS Labs: **72.7 million LiDAR points, each coloured from the camera image that saw
it**, with pedestrians, bikes, dogs, boats and cars removed.

## Controls

The default mode is **rail**: you move along the exact route the survey vehicle drove,
starting just after its U-turn where the long straight begins.

| key | action |
|---|---|
| `W` `S` / `↑` `↓` | move along the path |
| `A` `D` / `←` `→` | turn |
| `Ctrl` + `←` `→` | pivot in place |
| `PgUp` `PgDn` | rise and drop |
| drag | look around |

The `nav` button cycles **rail → walk → orbit → earth**. The `south · mid · north`
buttons jump along the route, and `overview` shows the whole corridor. Point size,
point budget, EDL shading, adaptive sizing and point shape are on the panel.

## How it is hosted

The point cloud is a Potree 2.0 octree of 454 MB. GitHub refuses files over 100 MiB,
so `pointclouds/run2_clean3/` holds it as five parts of at most 96 MiB
(`octree.bin.0` … `octree.bin.4`, described by `parts.json`). The viewer stitches
byte ranges back together across the parts. The bytes are identical to the original
octree (checked by SHA-256), so nothing is decimated.

Every piece the viewer reads comes from this site first. If GitHub fails, the viewer
switches automatically to a copy in the Hugging Face dataset
[`NishantPushparaju/hudson-esplanade-pointcloud`](https://huggingface.co/datasets/NishantPushparaju/hudson-esplanade-pointcloud).
It asks Hugging Face once for a direct CDN link, renewed before its one-hour expiry,
and reads the pieces from the CDN. That matters: Hugging Face allows an anonymous
visitor 3,000 requests per 5 minutes, and Potree reads the cloud as thousands of
small pieces (about 1,600 just to open it), so a direct-from-Hugging-Face viewer
was cut off within seconds of walking. Through the CDN link a visit costs about six
Hugging Face requests (measured: 751 CDN reads moved the count by 7).

Failed pieces are retried rather than drawn as holes, and a source that keeps failing
rests while the other serves. The panel's **served by** line shows which source is in
use. `?source=site` or `?source=hf` pins one source, for testing.

## Run it locally

Potree streams with HTTP Range requests, and Python's built-in `http.server` ignores
them (the page then fails with `offset is outside the bounds of the DataView`). Use a
range-capable server.

## If it is slow or blank

The page needs hardware-accelerated WebGL. If `chrome://gpu` shows `llvmpipe` or
"Software only", the browser is rendering on the CPU. On Linux machines whose display
runs on an unsupported integrated GPU, launch Chrome with
`--use-angle=vulkan --enable-features=Vulkan --ignore-gpu-blocklist`.

## Related

- **Gaussian-splat walkthrough** of the same route, photographic rather than points:
  https://huggingface.co/spaces/NishantPushparaju/hudson-esplanade
- **Pipeline code, project record and paper:** branch
  [`gaussian-splat-pipeline`](https://github.com/Nishant-ZFYII/Hudson-River-Map/tree/gaussian-splat-pipeline)

## History

Until December 2026 this site served the full 102.7 M-point survey map in ten corridor
segments, coloured by height. That version is in the git history at commit `a945e77`.
