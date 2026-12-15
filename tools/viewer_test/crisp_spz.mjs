// Copy of crisp.mjs for the full-SH .spz test: one capture, ext mode, ?base= selectable.
//   node crisp_spz.mjs <out.png> <s> [base=splats_sh/]
import puppeteer from 'puppeteer-core';
const [,, OUT, S, BASE = 'splats_sh/'] = process.argv;
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'new',
  args: ['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],
  defaultViewport: { width: 1920, height: 1080, deviceScaleFactor: 1 } });
const page = await browser.newPage();
page.on('console', m => { const t = m.text(); if (/error|hud|warn/i.test(t)) console.log('[page]', t.slice(0, 300)); });
page.on('pageerror', e => console.log('[pageerror]', String(e).slice(0, 300)));
await page.goto(`http://127.0.0.1:8805/?autostart&keep=3&s=${S}&base=${BASE}`, { waitUntil: 'load' });
const t0 = Date.now();
while (Date.now()-t0 < 180000){ await new Promise(r=>setTimeout(r,1000));
  const ok = await page.evaluate(() => (window.__hud?.loaded||[]).length >= 3).catch(()=>false); if (ok) break; }
console.log('loaded', await page.evaluate(() => JSON.stringify(window.__hud?.loaded)), (Date.now()-t0)/1000, 's');
await new Promise(r=>setTimeout(r,3000));
const err = await page.evaluate(() => document.getElementById('err')?.textContent || '');
if (err) console.log('ERR box:', err.slice(0, 500));
await page.evaluate(() => { for (const id of ['hud','keys','err']) { const e=document.getElementById(id); if (e) e.style.display='none'; } });
await new Promise(r=>setTimeout(r,500));
await page.screenshot({ path: OUT });
console.log('done fps', await page.evaluate(() => document.getElementById('m-fps')?.textContent));
await browser.close();
