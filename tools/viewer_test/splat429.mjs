// Offline: the Space page at its real static address; Hugging Face simulated from
// local files. The section list gets 429 twice (RateLimit t=4), section 1 a 503 once.
import puppeteer from 'puppeteer-core'; import fs from 'node:fs'; import path from 'node:path';
const LOCAL='http://127.0.0.1:8805';
const SPACE='/home/asas_labs/hudson/deliverables/hf_stage/space_spark', ORIGIN='https://nishantpushparaju-hudson-esplanade.static.hf.space';
const DATA='/home/asas_labs/hudson/deliverables/web_spark/splats_sh/', HFP='/datasets/NishantPushparaju/hudson-esplanade-splats/resolve/main/splats_sh/';
const CORS={'access-control-allow-origin':'*','access-control-expose-headers':'*'};
const T={'.html':'text/html','.js':'text/javascript','.json':'application/json','.css':'text/css'};
let man429=0, sec503=0, hfReq=0; const other=new Set();
const b=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:'new',
  args:['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],defaultViewport:{width:1280,height:800}});
const p=await b.newPage(); const errs=[]; const seen=[];
await p.setRequestInterception(true);
p.on('request', r=>{
  const u=new URL(r.url());
  if (u.origin===LOCAL && u.pathname.startsWith('/splats_sh/')){
    hfReq++; const f=u.pathname.split('/').pop();
    if (f==='manifest.json' && man429<2){ man429++; return r.respond({status:429,headers:{...CORS,ratelimit:'"resolvers";r=0;t=4'},body:'We had to rate limit you.'}); }
    if (/_01\.|chunk_01|01\.spz/.test(f) && sec503<1){ sec503++; return r.respond({status:503,headers:CORS,body:'busy'}); }
  } else if (u.origin!==LOCAL) other.add(u.host);
  r.continue();
});
p.on('pageerror',e=>errs.push(String(e).slice(0,150)));
await p.goto(LOCAL+'/index.html',{waitUntil:'load',timeout:90000});
await p.$eval('#go', b=>b.click());
for (let i=0;i<8;i++){ await new Promise(r=>setTimeout(r,1000)); seen.push(await p.evaluate(()=>document.getElementById('go')?.textContent || '(started)')); }
await p.waitForFunction(()=>!document.getElementById('gate'),{timeout:120000});
await new Promise(r=>setTimeout(r,25000));
const h=await p.evaluate(()=>({loaded:window.__hud.loaded, retries:window.__hud.retries, errs:window.__errs, waitShown: !!document.getElementById('wait') && !document.getElementById('wait').hidden}));
console.log('first 8 s of the start button:', [...new Set(seen)].join(' | '));
console.log('sections loaded:', JSON.stringify(h.loaded), '| retries:', h.retries, '| wait notice still up:', h.waitShown);
console.log('simulated: 429s', man429, ', 503s', sec503, '| Hugging Face requests', hfReq, '| page errors', errs.length?errs:(h.errs.length?h.errs:'none'));
console.log('file names in manifest:', JSON.parse(fs.readFileSync(DATA+'manifest.json')).chunks.slice(0,2).map(c=>c.file).join(', '));
await b.close();
