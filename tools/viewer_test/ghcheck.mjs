import puppeteer from 'puppeteer-core';
const b=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:'new',
  args:['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],
  defaultViewport:{width:1280,height:800}});
const p=await b.newPage(); const errs=[], net=[];
p.on('pageerror',e=>errs.push(String(e).slice(0,140)));
p.on('console',m=>{ if(m.type()==='error') errs.push('console: '+m.text().slice(0,140)); });
p.on('requestfailed',r=>net.push(r.url().slice(0,100)+' '+(r.failure()?.errorText||'')));
await p.goto('https://nishant-zfyii.github.io/Hudson-River-Map/',{waitUntil:'load',timeout:90000});
await new Promise(r=>setTimeout(r,45000));
const st=await p.evaluate(()=>({pts:document.body.innerText.match(/points\s+([\d.]+\s*M)/i)?.[1]||null,
  nav:document.getElementById('nav')?.textContent, canvas:!!document.querySelector('canvas')}));
await p.screenshot({path:'/home/asas_labs/hudson/deliverables/viewer_qa/github_live.png'});
console.log(JSON.stringify(st)); console.log('page/console errors:', errs.slice(0,6)); console.log('failed requests:', net.slice(0,6));
await b.close();
