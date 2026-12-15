// verify.mjs <file.ksplat> [source.splat] [sampleCount]
// Loads the .ksplat back through the library's SplatBuffer (the same parser
// KSplatLoader uses) and reports the gaussian count. If a source .splat is given,
// also measures position error. The encoder REORDERS splats (the standard
// partitioner sorts by distance from the scene centre and then buckets), so the
// comparison is nearest-neighbour against a spatial hash of the source, not index-wise.
import fs from 'node:fs';
import * as THREE from 'three';
import { SplatBuffer, SplatParser, KSplatLoader } from '@mkkellogg/gaussian-splats-3d';

const [, , kPath, srcPath, sampleArg] = process.argv;
const kbuf = fs.readFileSync(kPath);
const kab = new ArrayBuffer(kbuf.byteLength);
new Uint8Array(kab).set(kbuf);

const headerAb = kab.slice(0, SplatBuffer.HeaderSizeBytes);
KSplatLoader.checkVersion(headerAb);          // same version gate the viewer applies
const sb = new SplatBuffer(kab);
const out = {
    file: kPath, bytes: kbuf.byteLength,
    count: sb.getSplatCount(),
    sections: sb.sections.length,
    compressionLevel: sb.compressionLevel,
    shDegree: sb.getMinSphericalHarmonicsDegree(),
};

if (srcPath) {
    const sbuf = fs.readFileSync(srcPath);
    const n = sbuf.byteLength / 32;
    out.srcCount = n;
    out.countMatches = (n === sb.getSplatCount());

    // Spatial hash of every source position, 0.25 m cells.
    const CELL = 0.25;
    const sx = new Float64Array(n), sy = new Float64Array(n), sz = new Float64Array(n);
    const grid = new Map();
    for (let i = 0; i < n; i++) {
        const b = i * 32;
        const x = sbuf.readFloatLE(b), y = sbuf.readFloatLE(b + 4), z = sbuf.readFloatLE(b + 8);
        sx[i] = x; sy[i] = y; sz[i] = z;
        const key = `${Math.floor(x / CELL)},${Math.floor(y / CELL)},${Math.floor(z / CELL)}`;
        let cell = grid.get(key);
        if (!cell) { cell = []; grid.set(key, cell); }
        cell.push(i);
    }

    const sampleCount = sampleArg ? parseInt(sampleArg, 10) : 200;
    const c = new THREE.Vector3();
    let maxErr = 0, sumErr = 0, worst = null, unmatched = 0;
    const step = Math.max(1, Math.floor(sb.getSplatCount() / sampleCount));
    let sampled = 0;
    for (let gi = 0; gi < sb.getSplatCount(); gi += step) {
        sb.getSplatCenter(gi, c);
        sampled++;
        const cx = Math.floor(c.x / CELL), cy = Math.floor(c.y / CELL), cz = Math.floor(c.z / CELL);
        let best = Infinity, bestIdx = -1;
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
            const cell = grid.get(`${cx + dx},${cy + dy},${cz + dz}`);
            if (!cell) continue;
            for (const i of cell) {
                const d = Math.max(Math.abs(sx[i] - c.x), Math.abs(sy[i] - c.y), Math.abs(sz[i] - c.z));
                if (d < best) { best = d; bestIdx = i; }
            }
        }
        if (bestIdx < 0) { unmatched++; continue; }
        sumErr += best;
        if (best > maxErr) {
            maxErr = best;
            worst = { gi, srcIndex: bestIdx,
                      decoded: [c.x, c.y, c.z], source: [sx[bestIdx], sy[bestIdx], sz[bestIdx]] };
        }
    }
    out.sampled = sampled;
    out.unmatchedSamples = unmatched;
    out.maxAbsPositionErrorMetres = maxErr;
    out.meanAbsPositionErrorMetres = sumErr / (sampled - unmatched);
    out.worstSample = worst;
}
console.log(JSON.stringify(out, null, 1));
