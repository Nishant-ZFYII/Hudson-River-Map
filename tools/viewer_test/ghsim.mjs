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
p.on('request', r=>{
  const u=new URL(r.url());
  if (u.origin!==ORIGIN){ remote.add(u.host); return r.continue(); }
  let rel=decodeURIComponent(u.pathname);
  if (!rel.startsWith(BASEP)) return r.respond({status:404,contentType:'text/html',body:'<!DOCTYPE html>404'});
  rel=rel.slice(BASEP.length)||'index.html'; if (rel.endsWith('/')) rel+='index.html';
  const f=path.join(SITE,rel);
  if (!f.startsWith(SITE) || !fs.existsSync(f) || fs.statSync(f).isDirectory())
    return r.respond({status:404,contentType:'text/html',body:'<!DOCTYPE html><title>404</title>'});
  served.push(rel); r.respond({status:200,contentType:TYPES[path.extname(f)]||'application/octet-stream',body:fs.readFileSync(f)});
});
p.on('pageerror',e=>errs.push(String(e).slice(0,140)));
p.on('console',m=>{ if(m.type()==='error'||m.type()==='warning') errs.push(m.type()+': '+m.text().slice(0,140)); });
p.on('response',r=>{ if(r.status()>=400) bad.push(r.status()+' '+r.url().slice(0,110)); });
await p.goto(ORIGIN+BASEP,{waitUntil:'load',timeout:90000});
await new Promise(r=>setTimeout(r,40000));
const st=await p.evaluate(()=>({host:location.hostname, pts:document.body.innerText.match(/points\s+([\d.]+\s*M)/i)?.[1]||null,
  source:document.getElementById('csrc')?.textContent, extent:document.getElementById('cext')?.textContent,
  nav:document.getElementById('nav')?.textContent, rail:document.body.innerText.match(/(\d+) m of 1142/)?.[1]}));
await p.screenshot({path:'/home/asas_labs/hudson/deliverables/viewer_qa/github_sim.png'});
console.log(JSON.stringify(st));
console.log('files served from the staged repo:', served.length, '| remote hosts used:', [...remote].join(', '));
console.log('HTTP errors:', bad.length? bad : 'none');
console.log('console errors/warnings:', errs.length? errs.slice(0,8) : 'none');
await b.close();
