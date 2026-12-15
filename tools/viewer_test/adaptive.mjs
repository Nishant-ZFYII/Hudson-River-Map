import puppeteer from 'puppeteer-core';
const GPU=['--use-angle=vulkan','--enable-features=Vulkan','--ignore-gpu-blocklist'];
async function run(label, args, url, waitS){
  const b=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:'new',
    args:[...args,'--no-sandbox','--disable-gpu-sandbox'],defaultViewport:{width:1280,height:800}});
  const p=await b.newPage(); const errs=[]; p.on('pageerror',e=>errs.push(String(e).slice(0,120)));
  await p.goto(url,{waitUntil:'load'}).catch(e=>errs.push('goto '+e.message));
  await new Promise(r=>setTimeout(r,waitS*1000));
  const st=await p.evaluate(()=>({url:location.search, note:document.getElementById('note')?.hidden===false ? document.getElementById('note').textContent.slice(0,140) : null,
    fps:document.getElementById('m-fps')?.textContent, loaded:(window.__hud?.loaded||[])})).catch(e=>({err:String(e)}));
  console.log(label.padEnd(34), JSON.stringify(st), errs.length?('errors: '+errs.join(' | ')):'');
  await b.close();
}
await run('A GPU, default', GPU, 'http://127.0.0.1:8805/?autostart', 30);
await run('B GPU, forced auto-switch', GPU, 'http://127.0.0.1:8805/?autostart&lodfps=1000', 60);
await run('C no GPU flags (software)', [], 'http://127.0.0.1:8805/?autostart', 20);
