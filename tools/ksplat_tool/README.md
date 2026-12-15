# ksplat_tool

Converts antimatter15 `.splat` (32 bytes/gaussian, uncompressed float32) into
`.ksplat`, the native quantised format of @mkkellogg/gaussian-splats-3d -- the
same library the Hudson web viewer loads in the browser.

Why: `.splat` is raw float32 and barely compresses on the wire (measured gzip
15.3 -> 12.4 MB), and Hugging Face serves no content-encoding, so the full
15.3 MB crosses the network per fine section. `.ksplat` at compression level 1
stores 24 bytes/gaussian and is the format the viewer wants anyway, so the
browser skips the per-load .splat -> SplatBuffer conversion entirely.

This drives the LIBRARY'S OWN encoder (SplatParser -> SplatBufferGenerator ->
SplatBuffer); nothing about the .ksplat layout is reimplemented here. It runs
under plain Node with no browser shims: the browser globals in that bundle
(window.setTimeout, Blob, DOMParser) are only in the URL-loader paths, which
this never enters.

    node --max-old-space-size=6144 tosplat.mjs in.splat out.ksplat 1
    node --max-old-space-size=6144 verify.mjs out.ksplat in.splat 200

Requires Node >= 14 for ESM (v20.20.2 in use). node_modules is committed-in-place
so the exporter's --ksplat flag works without a network install.
