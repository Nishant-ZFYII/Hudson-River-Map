import puppeteer from 'puppeteer-core';
const b=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:'new',
  args:['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],defaultViewport:{width:1280,height:800}});
const p=await b.newPage(); const bad=[];
p.on('response',r=>{ if(r.status()>=400) bad.push(r.status()+' '+r.url().slice(0,90)); });
await p.goto('https://nishantpushparaju-hudson-esplanade.static.hf.space/index.html?autostart',{waitUntil:'load',timeout:90000});
await p.waitForFunction(()=>!document.getElementById('gate') && !document.getElementById('keys').hidden,{timeout:120000});
await new Promise(r=>setTimeout(r,3000));
const el=await p.$('#keys'); await el.screenshot({path:'/home/asas_labs/hudson/deliverables/viewer_qa/keys_panel.png'});
console.log('panel text:', JSON.stringify(await p.evaluate(()=>document.getElementById('keys').innerText)));
console.log('HTTP errors:', bad.length?bad:'none'); await b.close();
