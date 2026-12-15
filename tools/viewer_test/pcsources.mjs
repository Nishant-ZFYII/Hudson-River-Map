// Offline test of the map's two-source reader. The staged github_site is served
// at the real github.io address; Hugging Face (resolve -> 302 -> CDN) is
// simulated from the local copy. MODE: normal | sitedown | expiry | ratelimit | flaky
import puppeteer from 'puppeteer-core';
import fs from 'node:fs'; import path from 'node:path'; import crypto from 'node:crypto';
const MODE = process.env.MODE || 'normal', WALK = +(process.env.WALK || 40);
const SITE='/home/asas_labs/hudson/deliverables/github_site', ORIGIN='https://nishant-zfyii.github.io', BASEP='/Hudson-River-Map/';
const HFLOCAL='/home/asas_labs/hudson/present/viewer/pointclouds/run2_clean3/';
const HFP='/datasets/NishantPushparaju/hudson-esplanade-pointcloud/resolve/main/run2_clean3/';
const CDN='https://us.aws.cdn.hf.co';
const TYPES={'.html':'text/html','.js':'text/javascript','.css':'text/css','.json':'application/json','.png':'image/png','.svg':'image/svg+xml','.gif':'image/gif','.woff2':'font/woff2'};
const CORS={'access-control-allow-origin':ORIGIN,'access-control-expose-headers':'Content-Range,Accept-Ranges,RateLimit,RateLimit-Policy','accept-ranges':'bytes'};
const CDNCORS={'access-control-allow-origin':'*','access-control-expose-headers':'*'};
const n={site:0, siteFail:0, resolve:0, cdn:0, cdn403:0, r429:0, other:new Set()};
let linkSerial=0; const linkUses=new Map();
function rangeReply(r, file, extra={}, cors=CORS){
  const size=fs.statSync(file).size, m=(r.headers()['range']||'').match(/bytes=(\d+)-(\d*)/);
  if(!m) return r.respond({status:200,headers:{...cors,...extra},body:fs.readFileSync(file)});
  const a=+m[1], z=m[2]?Math.min(+m[2],size-1):size-1, buf=Buffer.alloc(z-a+1), fd=fs.openSync(file,'r');
  fs.readSync(fd,buf,0,buf.length,a); fs.closeSync(fd);
  return r.respond({status:206,headers:{...cors,...extra,'content-range':`bytes ${a}-${z}/${size}`},contentType:'application/octet-stream',body:buf});
}
const b=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:'new',
  args:['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist','--no-sandbox','--disable-gpu-sandbox'],defaultViewport:{width:1280,height:800}});
const p=await b.newPage(); const errs=[];
await p.setRequestInterception(true);
let first429=true;
p.on('request', r=>{
  const u=new URL(r.url());
  // the real CDN answers '*' (checked with curl): after a cross-origin redirect the browser sends Origin: null
  if (r.method()==='OPTIONS') return r.respond({status:204,headers:{...(u.origin===CDN?CDNCORS:CORS),'access-control-allow-headers':'*','access-control-allow-methods':'*'}});
  if (u.host==='huggingface.co' && u.pathname.startsWith(HFP)){
    const f=u.pathname.slice(HFP.length);
    if (f==='metadata.json') return r.respond({status:200,headers:CORS,contentType:'application/json',body:fs.readFileSync(HFLOCAL+f)});
    n.resolve++;
    if (MODE==='ratelimit' && first429){ first429=false; n.r429++;
      return r.respond({status:429,headers:{...CORS,'ratelimit':'"resolvers";r=0;t=5'},body:'We had to rate limit you.'}); }
    const id=++linkSerial, exp=Math.floor(Date.now()/1000)+3600;
    return r.respond({status:302,headers:{...CORS,location:`${CDN}/xet-bridge-us/fake/${f}?link=${id}&Expires=${exp}&Signature=x`}});
  }
  if (u.origin===CDN){
    n.cdn++; const f=u.pathname.split('/').pop(), id=u.searchParams.get('link');
    const uses=(linkUses.get(id)||0)+1; linkUses.set(id,uses);
    if (MODE==='expiry' && uses>400){ n.cdn403++; return r.respond({status:403,headers:CDNCORS,body:'<Error>Request has expired</Error>'}); }
    return rangeReply(r, HFLOCAL+f, {}, CDNCORS);
  }
  if (u.origin!==ORIGIN){ n.other.add(u.host); return r.respond({status:599,body:'offline'}); }
  let rel=decodeURIComponent(u.pathname);
  if (!rel.startsWith(BASEP)) return r.respond({status:404,body:'404'});
  rel=rel.slice(BASEP.length)||'index.html';
  const file=path.join(SITE,rel);
  if (!fs.existsSync(file)||fs.statSync(file).isDirectory()) return r.respond({status:404,contentType:'text/html',body:'<!DOCTYPE html>404'});
  if (rel.includes('pointclouds/')){
    n.site++;
    if (MODE==='sitedown'||MODE==='expiry'||MODE==='ratelimit'){ if(/octree\.bin\.\d/.test(rel)){ n.siteFail++; return r.respond({status:503,body:'down'}); } }
    if (MODE==='flaky' && /octree\.bin\.\d/.test(rel) && Math.random()<0.08){ n.siteFail++; return r.respond({status:503,body:'blip'}); }
    return rangeReply(r, file);
  }
  r.respond({status:200,contentType:TYPES[path.extname(file)]||'application/octet-stream',body:fs.readFileSync(file)});
});
p.on('pageerror',e=>errs.push(String(e).slice(0,160)));
p.on('response',r=>{ if(r.status()===404) errs.push('404 '+r.url().slice(0,120)); });
p.on('console',m=>{ if(/\[data\]|failed to load|trying again|LOADED/.test(m.text())) errs.push('log: '+m.text().slice(0,140)); });
p.on('console',m=>{ const t=m.text(); if(m.type()==='error' && !/status of 503|status of 429|status of 403/.test(t)) errs.push(t.slice(0,160)); });
await p.goto(ORIGIN+BASEP,{waitUntil:'load',timeout:90000});
const wait=ms=>new Promise(r=>setTimeout(r,ms));


if (process.env.DEBUG){
  await p.waitForFunction(()=>!!window.potreeFetchRange,{timeout:30000});
  const d = await p.evaluate(async (HF) => {
    const out = {};
    try { const r = await fetch(HF + 'octree.bin.png', { headers: { Range: 'bytes=0-0' } });
          out.resolve = { status: r.status, redirected: r.redirected, url: r.url.slice(0, 90) }; }
    catch (e) { out.resolveErr = String(e); }
    return out;
  }, 'https://huggingface.co' + HFP);
  console.log('DEBUG', JSON.stringify(d), '| logs:', JSON.stringify(errs.slice(0,6)));
  await b.close(); process.exit(0);
}

if (process.env.BUTTONS){
  const wait=ms=>new Promise(r=>setTimeout(r,ms));
  await p.waitForFunction(()=>document.getElementById('cdata')?.textContent.includes('GitHub'),{timeout:60000});
  await wait(15000);
  const st = async tag => { const o = await p.evaluate(()=>{ const pc=viewer.scene.pointclouds[0], c=viewer.scene.view.position;
      return { at: document.getElementById('railpos')?.textContent, nav: document.getElementById('nav').textContent,
               cam: [c.x,c.y,c.z].map(Math.round), drawing: (pc.numVisiblePoints/1e6).toFixed(1)+' M', clouds: viewer.scene.pointclouds.length }; });
    await p.screenshot({path:`/home/asas_labs/hudson/deliverables/viewer_qa/btn2_${tag}.png`});
    console.log(tag.padEnd(16), JSON.stringify(o)); };
  const click = async sel => { await p.$eval(sel, b => b.click()); };
  console.log('cloud button present:', !!(await p.$('#cloud')));
  await st('start');
  for (const [sel, tag] of [['[data-wp="2"]','mid'],['[data-wp="4"]','north'],['[data-wp="1"]','dot1'],['[data-wp="0"]','south'],['#over','overview'],['[data-wp="3"]','dot3_orbit']]){
    await click(sel); await wait(9000); await st(tag);
  }
  console.log('page errors:', errs.filter(e=>!e.startsWith('log: LOADED')).slice(0,4));
  await b.close(); process.exit(0);
}
// 1. byte-exactness: ranges across part boundaries, ends, random spots, hierarchy
const parts=JSON.parse(fs.readFileSync(SITE+'/pointclouds/run2_clean3/parts.json')), C=parts.octree.chunk, S=parts.octree.size;
const R=[[0,99],[S-50,S-1],[S-1,S-1]]; for(let k=1;k<parts.octree.files.length;k++){ const B=k*C; R.push([B-100,B+100],[B-1,B],[B,B+5],[B-3000000,B+2000000]); }
for(let i=0;i<12;i++){ const a=Math.floor(Math.random()*(S-4e6)); R.push([a, a+Math.floor(Math.random()*3e6)]); }
const ORIG=HFLOCAL+'octree.bin.png', fd=fs.openSync(ORIG,'r');
const want=R.map(([a,z])=>{ const buf=Buffer.alloc(z-a+1); fs.readSync(fd,buf,0,buf.length,a); return crypto.createHash('sha256').update(buf).digest('hex'); });
const H=fs.readFileSync(HFLOCAL+'hierarchy.bin.png'); const hR=[[0,21],[22*100,22*400-1],[H.length-22,H.length-1]];
const hWant=hR.map(([a,z])=>crypto.createHash('sha256').update(H.subarray(a,z+1)).digest('hex'));
await p.waitForFunction(()=>!!window.potreeFetchRange,{timeout:30000});
const got=await p.evaluate(async (R,hR)=>{
  const hex=b=>[...new Uint8Array(b)].map(x=>x.toString(16).padStart(2,'0')).join('');
  const o=[]; for(const [a,z] of R) o.push(hex(await crypto.subtle.digest('SHA-256', await window.potreeFetchRange('x/../octree.bin.png', BigInt(a), BigInt(z)))));
  const h=[]; for(const [a,z] of hR) h.push(hex(await crypto.subtle.digest('SHA-256', await window.potreeFetchRange('x/../hierarchy.bin.png', BigInt(a), BigInt(z)))));
  return {o,h};
}, R, hR);
const okO=got.o.filter((g,i)=>g===want[i]).length, okH=got.h.filter((g,i)=>g===hWant[i]).length;
console.log(`[${MODE}] byte-exact ranges: octree ${okO}/${R.length} (incl. ${4*(parts.octree.files.length-1)} across part boundaries), hierarchy ${okH}/${hR.length}`);

// 2. a real visit: open, then walk
await wait(25000);
await p.focus('body'); await p.keyboard.down('KeyW'); await wait(WALK*1000); await p.keyboard.up('KeyW'); await wait(8000);
const st=await p.evaluate(()=>{ const pc=viewer.scene.pointclouds[0];
  return { pos: document.getElementById('railpos')?.textContent, servedBy: document.getElementById('cdata')?.textContent,
    points: document.getElementById('npts')?.textContent, visible: pc ? (pc.numVisiblePoints/1e6).toFixed(1)+' M' : 'none',
    stuck: Potree.numNodesLoading, stat: window.__pc };});
await p.screenshot({path:`/home/asas_labs/hudson/deliverables/viewer_qa/pc_${MODE}.png`});
console.log(`[${MODE}] after walk: at ${st.pos}; drawing ${st.visible} of ${st.points}; served by "${st.servedBy}"; nodes still loading: ${st.stuck}`);
console.log(`[${MODE}] page counters: ${JSON.stringify({site:st.stat.site,hf:st.stat.hf,retries:st.stat.retries,resolves:st.stat.resolves,rested:st.stat.rested.slice(0,3)})}`);
console.log(`[${MODE}] network: site ${n.site} (${n.siteFail} failed on purpose) | Hugging Face resolve ${n.resolve} (429s ${n.r429}) | CDN ${n.cdn} (403 expired ${n.cdn403}) | other hosts ${[...n.other].join(',')||'none'}`);
console.log(`[${MODE}] page errors: ${errs.length? JSON.stringify(errs.slice(0,4)) : 'none'}`);
await b.close();
