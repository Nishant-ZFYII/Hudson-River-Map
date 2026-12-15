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

The point cloud is a Potree 2.0 octree of 454 MB. GitHub caps a single file at 100 MB,
so the octree lives in a Hugging Face dataset,
[`NishantPushparaju/hudson-esplanade-pointcloud`](https://huggingface.co/datasets/NishantPushparaju/hudson-esplanade-pointcloud),
and streams from there. Hugging Face allows the cross-origin byte-range reads Potree
uses. This repository holds only the viewer (about 54 MB). When the page is opened
from disk instead of `github.io`, it loads `pointclouds/run2_clean3/` locally;
`?remote` forces the Hugging Face copy.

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
