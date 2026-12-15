import puppeteer from 'puppeteer-core';
const [,, OUT, S, YAW] = process.argv;
const b=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:'new',
  args:['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],
  defaultViewport:{width:1280,height:960,deviceScaleFactor:1}});
const p=await b.newPage();
await p.goto(`http://127.0.0.1:8805/?autostart&s=${S}&yaw=${YAW}`,{waitUntil:'load'});
const t0=Date.now();
while(Date.now()-t0<120000){ await new Promise(r=>setTimeout(r,1000));
  if (await p.evaluate(()=>(window.__hud?.loaded||[]).length>=4).catch(()=>false)) break; }
await new Promise(r=>setTimeout(r,3000));
await p.evaluate(()=>{for(const id of ['hud','keys','err','note']){const e=document.getElementById(id); if(e) e.style.display='none';}});
await new Promise(r=>setTimeout(r,500));
await p.screenshot({path:OUT});
console.log('spark', S, YAW, await p.evaluate(()=>JSON.stringify(window.__hud?.resident)));
await b.close();
