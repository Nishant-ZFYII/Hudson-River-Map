// tosplat.mjs -- convert antimatter15 .splat -> .ksplat using the library's own encoder.
//
// Usage: node --max-old-space-size=6144 tosplat.mjs <in.splat> <out.ksplat> [compressionLevel]
//
// No browser shims are needed: SplatParser.parseStandardSplatToUncompressedSplatArray
// and SplatBuffer.generateFromUncompressedSplatArrays are pure data code. The browser
// globals in this bundle (window.setTimeout, Blob, DOMParser) live only in the
// *URL loader* paths, which we never touch.
import fs from 'node:fs';
import * as THREE from 'three';
import { SplatParser, SplatBuffer, SplatBufferGenerator } from '@mkkellogg/gaussian-splats-3d';

const [, , inPath, outPath, levelArg] = process.argv;
if (!inPath || !outPath) {
    console.error('usage: tosplat.mjs <in.splat> <out.ksplat> [compressionLevel]');
    process.exit(2);
}
const compressionLevel = levelArg === undefined ? 1 : parseInt(levelArg, 10);
if (![0, 1, 2].includes(compressionLevel)) {
    console.error('compressionLevel must be 0, 1 or 2');
    process.exit(2);
}

const buf = fs.readFileSync(inPath);
if (buf.byteLength % SplatParser.RowSizeBytes !== 0) {
    console.error(`not a 32-byte-row .splat: ${buf.byteLength} bytes`);
    process.exit(1);
}
// Copy into a standalone, 4-byte-aligned ArrayBuffer: Buffer views share a pooled
// ArrayBuffer at an arbitrary offset, and the parser builds Float32Array views
// straight onto it, which throws on an unaligned offset.
const ab = new ArrayBuffer(buf.byteLength);
new Uint8Array(ab).set(buf);
const srcCount = buf.byteLength / SplatParser.RowSizeBytes;

const splatArray = SplatParser.parseStandardSplatToUncompressedSplatArray(ab);
if (splatArray.splatCount !== srcCount) {
    console.error(`parser returned ${splatArray.splatCount}, expected ${srcCount}`);
    process.exit(1);
}

// alphaRemovalThreshold = 0 so that no gaussian is silently dropped: the default of 1
// would discard any splat with alpha 0 and change the count.
const generator = SplatBufferGenerator.getStandardGenerator(
    0,                     // alphaRemovalThreshold
    compressionLevel,
    0,                     // sectionSize: 0 => one section holding every splat
    new THREE.Vector3(),   // sceneCenter
    SplatBuffer.BucketBlockSize,
    SplatBuffer.BucketSize,
);
const splatBuffer = generator.generateFromUncompressedSplatArray(splatArray);

if (splatBuffer.getSplatCount() !== srcCount) {
    console.error(`encoder produced ${splatBuffer.getSplatCount()} splats, expected ${srcCount}`);
    process.exit(1);
}

fs.writeFileSync(outPath, Buffer.from(splatBuffer.bufferData));
console.log(JSON.stringify({
    in: inPath, out: outPath, compressionLevel,
    count: splatBuffer.getSplatCount(),
    bytesIn: buf.byteLength,
    bytesOut: splatBuffer.bufferData.byteLength,
}));
