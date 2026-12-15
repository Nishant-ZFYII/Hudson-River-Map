import puppeteer from 'puppeteer-core';
const OUT='/home/asas_labs/hudson/deliverables/viewer_qa/crisp';
const b = await puppeteer.launch({ executablePath:'/usr/bin/google-chrome', headless:'new',
  args:['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],
  defaultViewport:{width:1920,height:1080,deviceScaleFactor:1}});
for (const [tag,q] of [['sh_full',''],['sh_lod25','&lod'],['sh_lod12','&lod&budget=1200000']]){
  const p=await b.newPage(); const errs=[]; p.on('pageerror',e=>errs.push(String(e)));
  await p.goto(`http://127.0.0.1:8805/?autostart&s=210${q}`,{waitUntil:'load'});
  const t0=Date.now();
  while(Date.now()-t0<120000){ await new Promise(r=>setTimeout(r,1000));
    if (await p.evaluate(()=> (window.__hud?.loaded||[]).length>=3).catch(()=>false)) break; }
  await new Promise(r=>setTimeout(r,4000));
  const fps=await p.evaluate(()=>document.getElementById('m-fps')?.textContent);
  await p.evaluate(()=>{for(const id of ['hud','keys','err']){const e=document.getElementById(id); if(e) e.style.display='none';}});
  await new Promise(r=>setTimeout(r,500));
  await p.screenshot({path:`${OUT}/crisp_${tag}.png`});
  console.log(tag,'fps',fps,'secs',((Date.now()-t0)/1000).toFixed(0),'errors',errs.length);
  await p.close();
}
await b.close();
