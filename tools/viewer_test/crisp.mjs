import puppeteer from 'puppeteer-core';
const [,, OUT, S] = process.argv;
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'new',
  args: ['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],
  defaultViewport: { width: 1920, height: 1080, deviceScaleFactor: 1 } });
for (const mode of ['packed', 'ext']){
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:8805/?autostart&keep=3&s=${S}` + (mode==='packed' ? '&packed' : ''), { waitUntil: 'load' });
  const t0 = Date.now();
  while (Date.now()-t0 < 90000){ await new Promise(r=>setTimeout(r,1000));
    const ok = await page.evaluate(() => (window.__hud?.loaded||[]).length >= 3).catch(()=>false); if (ok) break; }
  await new Promise(r=>setTimeout(r,3000));
  await page.evaluate(() => { for (const id of ['hud','keys','err']) { const e=document.getElementById(id); if (e) e.style.display='none'; } });
  await new Promise(r=>setTimeout(r,500));
  await page.screenshot({ path: `${OUT}/crisp_${mode}.png` });
  console.log(mode, 'done', await page.evaluate(() => document.getElementById('m-fps')?.textContent));
  await page.close();
}
await browser.close();
