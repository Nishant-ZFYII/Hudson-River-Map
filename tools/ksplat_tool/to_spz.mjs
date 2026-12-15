// .ply (3DGS binary_little_endian, LOCAL coords) -> .spz via Spark's OWN encoder.
//
//   node --max-old-space-size=8192 to_spz.mjs in.ply out.spz [fractionalBits=16] [maxSh=3] [version=3]
//
// Spark 2.4's transcodeSpz runs its Rust/WASM decoder+encoder; the WASM is
// inlined base64 in spark.module.js, so it runs under plain Node with NO
// browser shims (verified: the import and the transcode touch no DOM/fetch).
//
// fractionalBits: spz stores each coordinate as 24-bit signed fixed point,
// i.e. range +/- 2^(23-fb) m with step 2^-fb m.
//   fb=16 -> +/-128 m, step 15.3 um.  Sections reach |local| <= ~41 m, so 3x headroom.
//   The source centres are float32 WORLD coords at |x| ~ 1000 m, whose ulp is already
//   61 um (512..1024 m) / 122 um (>1024 m), so a 15 um grid adds nothing measurable.
//   fb=17 (+/-64 m) would leave only 1.5x headroom; Spark's default 12 is a 244 um grid.
// The python exporter asserts max|local| < 2^(23-fb) before calling this.
import { readFileSync, writeFileSync } from 'node:fs';
import { transcodeSpz } from '../spark_viewer/node_modules/@sparkjsdev/spark/dist/spark.module.js';

const [,, IN, OUT, FB = '16', MAXSH = '3', VER = '3'] = process.argv;
if (!IN || !OUT) { console.error('usage: to_spz.mjs in.ply out.spz [fb] [maxSh] [version]'); process.exit(2); }
const t0 = Date.now();
const fileBytes = new Uint8Array(readFileSync(IN));
const { fileBytes: out, clippedCount } = await transcodeSpz({
  inputs: [{ fileBytes, fileType: 'ply', pathOrUrl: IN }],   // no transform: file is already LOCAL
  maxSh: parseInt(MAXSH, 10),
  fractionalBits: parseInt(FB, 10),
  opacityThreshold: 0,
  version: parseInt(VER, 10),
});
writeFileSync(OUT, out);
console.log(JSON.stringify({ in: IN, out: OUT, in_bytes: fileBytes.length, out_bytes: out.length,
  clippedCount, fractionalBits: +FB, maxSh: +MAXSH, version: +VER, secs: (Date.now() - t0) / 1000 }));
