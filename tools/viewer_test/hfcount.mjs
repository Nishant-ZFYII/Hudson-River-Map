// Serve the STAGED github_site folder at the real github.io address (request
// interception), so the page runs exactly as it will after the push: same
// hostname, same /Hudson-River-Map/ path, point cloud from Hugging Face over
// the real network. Anything the repo does not contain gets GitHub's 404.
import puppeteer from 'puppeteer-core';
import fs from 'node:fs'; import path from 'node:path';
const SITE='/home/asas_labs/hudson/deliverables/github_site';
const ORIGIN='https://nishant-zfyii.github.io', BASEP='/Hudson-River-Map/';
const TYPES={'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.css':'text/css','.json':'application/json',
  '.png':'image/png','.jpg':'image/jpeg','.svg':'image/svg+xml','.gif':'image/gif','.woff':'font/woff','.woff2':'font/woff2','.ttf':'font/ttf'};
const b=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:'new',
  args:['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],
  defaultViewport:{width:1280,height:800}});
const p=await b.newPage(); const errs=[], bad=[], served=[], remote=new Set();
await p.setRequestInterception(true);

// Hugging Face requests are answered from the LOCAL copy (no quota used) and counted.
const LOCALPC='/home/asas_labs/hudson/present/viewer/pointclouds/run2_clean3/';
const HFPC='/datasets/NishantPushparaju/hudson-esplanade-pointcloud/resolve/main/run2_clean3/';
let hfReq=0, hfBytes=0; const perWin=[]; const t0=Date.now();
p.on('request', r=>{
  const u=new URL(r.url());
  if (u.host==='huggingface.co' && u.pathname.startsWith(HFPC)){
    hfReq++; perWin.push(Date.now()-t0);
    const name=u.pathname.slice(HFPC.length);
    const f=LOCALPC+name; if(!fs.existsSync(f)) return r.respond({status:404,body:'missing '+name});
    const size=fs.statSync(f).size, rg=(r.headers()['range']||'').match(/bytes=(\d+)-(\d*)/);
    const cors={'access-control-allow-origin':'*','access-control-expose-headers':'Content-Range,Accept-Ranges','accept-ranges':'bytes'};
    if (r.method()==='OPTIONS') return r.respond({status:204,headers:{...cors,'access-control-allow-headers':'range','access-control-allow-methods':'GET'}});
    const fd=fs.openSync(f,'r');
    if (rg){ const a=+rg[1], z=rg[2]?Math.min(+rg[2],size-1):size-1; const buf=Buffer.alloc(z-a+1); fs.readSync(fd,buf,0,buf.length,a); fs.closeSync(fd);
      hfBytes+=buf.length; return r.respond({status:206,headers:{...cors,'content-range':`bytes ${a}-${z}/${size}`},contentType:'application/octet-stream',body:buf}); }
    const buf=fs.readFileSync(f); fs.closeSync(fd); hfBytes+=buf.length;
    return r.respond({status:200,headers:cors,contentType:name.endsWith('.json')?'application/json':'application/octet-stream',body:buf});
  }
  if (u.origin!==ORIGIN){ remote.add(u.host); return r.respond({status:599,body:'blocked in offline test'}); }
  let rel=decodeURIComponent(u.pathname);
  if (!rel.startsWith(BASEP)) return r.respond({status:404,contentType:'text/html',body:'<!DOCTYPE html>404'});
  rel=rel.slice(BASEP.length)||'index.html'; if (rel.endsWith('/')) rel+='index.html';
  const f=path.join(SITE,rel);
  if (!f.startsWith(SITE) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) return r.respond({status:404,contentType:'text/html',body:'404'});
  r.respond({status:200,contentType:TYPES[path.extname(f)]||'application/octet-stream',body:fs.readFileSync(f)});
});
p.on('pageerror',e=>errs.push(String(e).slice(0,140)));
await p.goto(ORIGIN+BASEP,{waitUntil:'load',timeout:90000});
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const rep=tag=>p.evaluate(()=>document.getElementById('railpos')?.textContent).then(pos=>
  console.log(`${tag.padEnd(26)} requests to Hugging Face so far: ${String(hfReq).padStart(5)}  (${(hfBytes/1048576).toFixed(0)} MB)  at ${pos}`));
await wait(30000); await rep('opened, standing still');
await p.focus('body'); await p.keyboard.down('KeyW');
for (let i=1;i<=6;i++){ await wait(10000); await rep(`walking ${i*10} s`); }
await p.keyboard.up('KeyW');
await wait(10000); await rep('stopped');
console.log('page errors:', errs.slice(0,3), '| non-HF remote hosts attempted:', [...remote].join(',')||'none');
await b.close();
