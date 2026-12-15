// Drives the system Chrome headlessly on the RTX 5090 (ANGLE over Vulkan) and
// verifies the walkthrough section by section, then end to end.
//   node sweep.mjs <outdir>
import puppeteer from 'puppeteer-core';
import fs from 'fs';
const OUT = process.argv[2];
fs.mkdirSync(OUT, { recursive: true });
const BASE = process.env.VIEWER_URL || 'http://127.0.0.1:8805/';
const man = JSON.parse(fs.readFileSync('/home/asas_labs/hudson/deliverables/web_spark/splats_local/manifest.json','utf8'));
const sEnd = c => (c.s1 == null ? man.length : c.s1);

const browser = await puppeteer.launch({
  executablePath: '/usr/bin/google-chrome',
  headless: 'new',
  args: ['--use-angle=vulkan', '--enable-features=Vulkan', '--ignore-gpu-blocklist',
         '--no-sandbox', '--window-size=1280,800', '--disable-gpu-sandbox'],
  defaultViewport: { width: 1280, height: 800 },
});

async function open(url){
  const page = await browser.newPage();
  const logs = [], errs = [];
  page.on('console', m => logs.push(m.text()));
  page.on('pageerror', e => errs.push(String(e)));
  await page.goto(url, { waitUntil: 'load', timeout: 60000 });
  return { page, logs, errs };
}
const hud = page => page.evaluate(() => ({
  ...(window.__hud || {}),
  pos: document.getElementById('m-pos')?.textContent,
  sec: document.getElementById('m-chunk')?.textContent,
  drawn: document.getElementById('m-drawn')?.textContent,
  fps: document.getElementById('m-fps')?.textContent,
  err: document.getElementById('err')?.hidden === false ? document.getElementById('err').textContent : null,
}));
const renderer = await (async () => {
  const { page } = await open('about:blank');
  const r = await page.evaluate(() => {
    const gl = document.createElement('canvas').getContext('webgl2');
    const d = gl && gl.getExtension('WEBGL_debug_renderer_info');
    return gl ? gl.getParameter(d ? d.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : 'NO WEBGL';
  });
  await page.close(); return r;
})();
console.log('renderer:', renderer);

// ---- 1. every section, jumped to directly --------------------------------
const results = [];
for (const c of (process.env.SKIP_SECTIONS ? [] : man.chunks)){
  const mid = +( (c.s0 + Math.min(sEnd(c), c.s0 + 60)) / 2 ).toFixed(1);
  const { page, logs, errs } = await open(`${BASE}?autostart&s=${mid}`);
  const t0 = Date.now(); let ok = false, h;
  while (Date.now() - t0 < 90000){
    await new Promise(r => setTimeout(r, 1000));
    h = await hud(page).catch(() => ({}));
    if ((h.loaded || []).includes(c.index)) { ok = true; break; }
    if (h.err) break;
  }
  await new Promise(r => setTimeout(r, 2500));          // let a few frames settle
  h = await hud(page).catch(() => ({}));
  const shot = `${OUT}/section_${String(c.index).padStart(2,'0')}_s${Math.round(mid)}.png`;
  await page.screenshot({ path: shot });
  const rec = { section: c.index, s: mid, loaded_own_section: ok, secs_to_load: ok ? +((Date.now()-t0)/1000).toFixed(1) : null,
                resident: h.resident, hud_section: h.sec, fps: h.fps, drawn: h.drawn,
                page_errors: errs.concat(h.err ? [h.err] : []),
                console_errors: logs.filter(l => /error|fail|exception/i.test(l) && !/MaxListeners|ObjectMultiplex/.test(l)).slice(0,5),
                screenshot: shot };
  results.push(rec);
  console.log(JSON.stringify(rec));
  await page.close();
}

// ---- 2. drive the whole route continuously ---------------------------------
const SPEED = parseFloat(process.env.DRIVE || '14');
const { page, errs } = await open(`${BASE}?autostart&drive=${SPEED}`);
const drive = { speed: SPEED, samples: [], gaps: [] };
const t0 = Date.now();
let lastShot = -1;
while (Date.now() - t0 < (man.length / SPEED + 600) * 1000){
  await new Promise(r => setTimeout(r, 1000));
  const h = await hud(page).catch(() => ({}));
  const s = (typeof h.s === 'number') ? h.s : parseFloat((h.pos || '0').split(' ')[0]);
  const here = man.chunks.find(c => s >= c.s0 && s < sEnd(c));
  const haveHere = here && (h.loaded || []).includes(here.index) && (h.resident || []).includes(here.index);
  drive.samples.push({ t: +((Date.now()-t0)/1000).toFixed(0), s, here: here?.index, resident: h.resident, fps: h.fps, haveHere });
  if (here && !haveHere) drive.gaps.push({ s, section: here.index, resident: h.resident });
  const bucket = Math.floor(s / 120);
  if (bucket !== lastShot){ lastShot = bucket;
    await page.screenshot({ path: `${OUT}/drive_${String(Math.round(s)).padStart(4,'0')}m.png` }); }
  if (s >= man.length - 1) break;
}
drive.page_errors = errs;
drive.blocked_s = await page.evaluate(() => (window.__hud || {}).blocked_s || 0).catch(() => null);
drive.total_s = (Date.now() - t0) / 1000;
drive.events = await page.evaluate(() => (window.__hud || {}).events || []).catch(() => []);
await page.close();
await browser.close();
fs.writeFileSync(`${OUT}/report.json`, JSON.stringify({ renderer, results, drive }, null, 1));
console.log('\nDRIVE: samples', drive.samples.length, ' seconds inside a section that was NOT loaded:', drive.gaps.length, ' seconds paused waiting for data:', drive.blocked_s, ' total s:', drive.total_s);
console.log('wrote', `${OUT}/report.json`);
