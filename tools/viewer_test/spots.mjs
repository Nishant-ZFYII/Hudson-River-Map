import puppeteer from 'puppeteer-core';
const URL0 = process.env.VIEWER_URL || 'http://127.0.0.1:8805/';
const OUT = process.argv[2]; const SPOTS = process.argv.slice(3).map(Number);
import fs from 'fs'; fs.mkdirSync(OUT,{recursive:true});
const b=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:'new',
  args:['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],
  defaultViewport:{width:1280,height:800}});
for (const s of SPOTS){
  const p=await b.newPage(); const errs=[]; p.on('pageerror',e=>errs.push(String(e).slice(0,120)));
  await p.goto(`${URL0}?autostart&s=${s}`,{waitUntil:'load'});
  const t0=Date.now(); let h={};
  while(Date.now()-t0<180000){ await new Promise(r=>setTimeout(r,1000));
    h=await p.evaluate(()=>({loaded:window.__hud?.loaded||[], resident:window.__hud?.resident||[]})).catch(()=>({}));
    if ((h.loaded||[]).length>=4) break; }
  await new Promise(r=>setTimeout(r,3000));
  const fps=await p.evaluate(()=>document.getElementById('m-fps')?.textContent);
  await p.screenshot({path:`${OUT}/spot_${String(s).padStart(4,'0')}.png`});
  console.log(`s=${s}  resident ${JSON.stringify(h.resident)}  fps ${fps}  load ${((Date.now()-t0)/1000).toFixed(0)} s  errors ${errs.length}`);
  await p.close();
}
await b.close();
