import puppeteer from 'puppeteer-core';
const b=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:'new',
  args:['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],defaultViewport:{width:1280,height:800}});
const p=await b.newPage(); const hosts={}; const errs=[];
p.on('request', r=>{ const h=new URL(r.url()).host; hosts[h]=(hosts[h]||0)+1; });
p.on('pageerror',e=>errs.push(String(e).slice(0,120)));
p.on('console',m=>{ if(/\[data\]/.test(m.text())) errs.push(m.text().slice(0,120)); });
await p.goto('http://127.0.0.1:8777/index.html?source=hf',{waitUntil:'load',timeout:90000});
await new Promise(r=>setTimeout(r,25000));
const s=await p.evaluate(()=>({served:document.getElementById('cdata')?.textContent, stat:window.__pc, vis:(viewer.scene.pointclouds[0]?.numVisiblePoints/1e6).toFixed(1)}));
await p.screenshot({path:'/home/asas_labs/hudson/deliverables/viewer_qa/pc_hf_live.png'});
console.log('served by:', s.served, '| pieces from Hugging Face side:', s.stat.hf, '| link requests:', s.stat.resolves, '| drawing', s.vis, 'M');
console.log('requests by host:', JSON.stringify(hosts)); console.log('warnings/errors:', errs.length?errs.slice(0,4):'none');
await b.close();
