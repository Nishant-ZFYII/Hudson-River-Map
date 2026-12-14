#!/usr/bin/env python3
"""Assemble a self-contained WebGL point-cloud viewer for the Hudson map.

Writes one HTML file with the cloud and both trajectories embedded as base64,
rendered with raw WebGL2 -- no external scripts, so it works under a strict CSP
and can be published as a shareable link.

    python3 build_viewer.py --out present/hudson_viewer.html
"""
import argparse
import base64
import json
import sys

import numpy as np
from matplotlib import cm

sys.path.insert(0, '/home/asas_labs/hudson')
from mapio import read_pcd_xyzi              # noqa: E402
from rerender import load_keyframe_poses     # noqa: E402

HTML = r"""<title>Hudson Esplanade Point Cloud</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500&display=swap">
<style>
:root{
  --ground:#E8EBEC; --panel:#FBFCFC; --ink:#131C21; --ink-dim:#5C6B73;
  --line:#C9D2D6; --accent:#12707F; --accent-soft:#2AA5B8; --oxide:#C6522E;
  --canvas-bg:#0B1116;
}
:root:not([data-theme="light"]){ @media (prefers-color-scheme: dark){
  --ground:#0B1116; --panel:#111A20; --ink:#E4EAEC; --ink-dim:#8B9CA4;
  --line:#22313A; --accent:#2AA5B8; --accent-soft:#4FC3D4; --oxide:#E0714A;
}}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --ground:#0B1116; --panel:#111A20; --ink:#E4EAEC; --ink-dim:#8B9CA4;
  --line:#22313A; --accent:#2AA5B8; --accent-soft:#4FC3D4; --oxide:#E0714A;
}}
:root[data-theme="dark"]{
  --ground:#0B1116; --panel:#111A20; --ink:#E4EAEC; --ink-dim:#8B9CA4;
  --line:#22313A; --accent:#2AA5B8; --accent-soft:#4FC3D4; --oxide:#E0714A;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--ground);color:var(--ink);
  font-family:"IBM Plex Sans","Helvetica Neue",Arial,sans-serif;overflow:hidden}
#wrap{display:grid;grid-template-columns:302px 1fr;height:100dvh}
@media(max-width:820px){#wrap{grid-template-columns:1fr;grid-template-rows:auto 1fr}}
aside{background:var(--panel);border-right:1px solid var(--line);
  padding:22px 20px;display:flex;flex-direction:column;gap:20px;overflow-y:auto}
@media(max-width:820px){aside{border-right:0;border-bottom:1px solid var(--line);
  flex-direction:row;flex-wrap:wrap;gap:14px;padding:14px 16px}}
h1{font-family:"IBM Plex Sans Condensed",sans-serif;font-weight:700;
  font-size:23px;line-height:1.12;margin:0;letter-spacing:-.015em;text-wrap:balance}
.sub{color:var(--ink-dim);font-size:12.5px;line-height:1.5;margin:6px 0 0}
.lab{font-family:"IBM Plex Sans Condensed",sans-serif;text-transform:uppercase;
  letter-spacing:.11em;font-size:10.5px;color:var(--ink-dim);font-weight:600;
  margin:0 0 8px;display:block}
.readout{display:grid;grid-template-columns:1fr auto;gap:3px 12px;
  font-family:"IBM Plex Mono",monospace;font-size:12px;font-variant-numeric:tabular-nums}
.readout dt{color:var(--ink-dim)}
.readout dd{margin:0;text-align:right}
.grp{display:flex;flex-wrap:wrap;gap:6px}
button{font-family:"IBM Plex Sans Condensed",sans-serif;font-weight:600;
  font-size:11.5px;letter-spacing:.05em;text-transform:uppercase;
  background:transparent;color:var(--ink);border:1px solid var(--line);
  padding:7px 11px;cursor:pointer;transition:background .12s,border-color .12s}
button:hover{border-color:var(--accent);color:var(--accent)}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:#fff}
input[type=range]{width:100%;accent-color:var(--accent)}
canvas{display:block;width:100%;height:100%;background:var(--canvas-bg);cursor:grab}
canvas:active{cursor:grabbing}
#stage{position:relative;min-height:0}
#hint{position:absolute;left:14px;bottom:12px;font-family:"IBM Plex Mono",monospace;
  font-size:11px;color:#7E9099;background:rgba(11,17,22,.72);padding:6px 10px;
  border:1px solid #22313A;pointer-events:none}
.note{font-size:11.5px;color:var(--ink-dim);line-height:1.5;border-left:2px solid var(--oxide);
  padding-left:10px}
a{color:var(--accent)}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
<div id="wrap">
<aside>
  <div>
    <h1>Hudson River Park Esplanade</h1>
    <p class="sub">LiDAR survey, Pier 40 → Pier 25 · Tribeca / Hudson Square<br>ASAS Labs · 14 Aug 2026</p>
  </div>
  <div>
    <span class="lab">Survey</span>
    <dl class="readout">
      <dt>points shown</dt><dd id="npts">—</dd>
      <dt>full map</dt><dd>34,097,859</dd>
      <dt>corridor</dt><dd>191 × 1090 m</dd>
      <dt>runs</dt><dd>2 · 2,161 m</dd>
      <dt>duration</dt><dd>57 min</dd>
      <dt>LiDAR scans</dt><dd>33,299</dd>
    </dl>
  </div>
  <div>
    <span class="lab">Accuracy</span>
    <dl class="readout">
      <dt>localization</dt><dd>7.9 cm</dd>
      <dt>p95</dt><dd>20.4 cm</dd>
      <dt>absolute (GNSS)</dt><dd>±2.5 m</dd>
    </dl>
  </div>
  <div>
    <span class="lab">View</span>
    <div class="grp">
      <button data-view="plan">Plan</button>
      <button data-view="oblique" aria-pressed="true">Oblique</button>
      <button data-view="pier25">Pier 25</button>
      <button data-view="pier40">Pier 40</button>
    </div>
  </div>
  <div>
    <span class="lab">Colour</span>
    <div class="grp">
      <button data-col="0" aria-pressed="true">Height</button>
      <button data-col="1">Reflectivity</button>
    </div>
  </div>
  <div>
    <span class="lab">Point size <span id="psv" style="font-family:'IBM Plex Mono',monospace">2.0</span></span>
    <input id="ps" type="range" min="1" max="6" step="0.5" value="2">
  </div>
  <div>
    <span class="lab">Route</span>
    <div class="grp">
      <button data-tr="1" aria-pressed="true">Show runs</button>
    </div>
  </div>
  <p class="note">Absolute position is single-point GNSS, ±2.5 m — no RTK. The 7.9 cm figure is localization against this map, not absolute accuracy.</p>
</aside>
<div id="stage"><canvas id="c"></canvas>
  <div id="hint">drag orbit · wheel zoom · right-drag pan</div>
</div>
</div>
<script>
const META=__META__;
function unb64(s){const b=atob(s);const u=new Uint8Array(b.length);
  for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u;}
const POS=new Uint16Array(unb64("__POS__").buffer);
const COL=unb64("__COL__");
const REF=unb64("__REF__");
const TRJ=new Float32Array(unb64("__TRJ__").buffer);
const TRN=META.traj_counts;

const cv=document.getElementById('c');
const gl=cv.getContext('webgl2',{antialias:true});
if(!gl){document.getElementById('hint').textContent='WebGL2 unavailable in this browser';}

const vs=`#version 300 es
in vec3 p; in vec3 ch; in vec3 cr;
uniform mat4 mvp; uniform float ps; uniform float mode;
out vec3 vc;
void main(){ vc = mix(ch, cr, mode);
  vec4 q = mvp*vec4(p,1.0); gl_Position=q;
  gl_PointSize = max(1.0, ps*300.0/max(q.w,1.0)); }`;
const fs=`#version 300 es
precision highp float; in vec3 vc; out vec4 o;
void main(){ vec2 d=gl_PointCoord-0.5; if(dot(d,d)>0.25) discard; o=vec4(vc,1.0); }`;
const lvs=`#version 300 es
in vec3 p; uniform mat4 mvp; void main(){ gl_Position=mvp*vec4(p,1.0); }`;
const lfs=`#version 300 es
precision highp float; uniform vec3 col; out vec4 o; void main(){ o=vec4(col,1.0); }`;

function sh(t,s){const x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);
  if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))console.error(gl.getShaderInfoLog(x));return x;}
function prog(a,b){const p=gl.createProgram();gl.attachShader(p,sh(gl.VERTEX_SHADER,a));
  gl.attachShader(p,sh(gl.FRAGMENT_SHADER,b));gl.linkProgram(p);return p;}
const P=prog(vs,fs), L=prog(lvs,lfs);

const n=META.n, mn=META.mn, sc=META.scale;
const xyz=new Float32Array(n*3);
for(let i=0;i<n;i++){xyz[i*3]=mn[0]+POS[i*3]*sc[0];
  xyz[i*3+1]=mn[1]+POS[i*3+1]*sc[1];xyz[i*3+2]=mn[2]+POS[i*3+2]*sc[2];}
const ch=new Float32Array(n*3), cr=new Float32Array(n*3);
for(let i=0;i<n*3;i++){ch[i]=COL[i]/255;cr[i]=REF[i]/255;}

function buf(d,loc,prg){const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);
  gl.bufferData(gl.ARRAY_BUFFER,d,gl.STATIC_DRAW);
  const l=gl.getAttribLocation(prg,loc);gl.enableVertexAttribArray(l);
  gl.vertexAttribPointer(l,3,gl.FLOAT,false,0,0);return b;}
const vao=gl.createVertexArray();gl.bindVertexArray(vao);
gl.useProgram(P);buf(xyz,'p',P);buf(ch,'ch',P);buf(cr,'cr',P);
const lvao=gl.createVertexArray();gl.bindVertexArray(lvao);
gl.useProgram(L);buf(TRJ,'p',L);
gl.bindVertexArray(null);
document.getElementById('npts').textContent=n.toLocaleString();

const ctr=[(META.mn[0]+META.mx[0])/2,(META.mn[1]+META.mx[1])/2,(META.mn[2]+META.mx[2])/2];
let yaw=-1.15, pitch=0.62, dist=760, tgt=ctr.slice(), psz=2.0, cmode=0, showTr=1;

function mat(){
  const a=cv.width/cv.height, f=1/Math.tan(0.5*0.9);
  const near=1, far=6000;
  const pr=[f/a,0,0,0, 0,f,0,0, 0,0,(far+near)/(near-far),-1, 0,0,2*far*near/(near-far),0];
  const cp=Math.cos(pitch),sp=Math.sin(pitch),cy=Math.cos(yaw),sy=Math.sin(yaw);
  const eye=[tgt[0]+dist*cp*cy, tgt[1]+dist*cp*sy, tgt[2]+dist*sp];
  let z=[eye[0]-tgt[0],eye[1]-tgt[1],eye[2]-tgt[2]];
  let ln=Math.hypot(z[0],z[1],z[2]); z=z.map(v=>v/ln);
  let up=[0,0,1];
  let x=[up[1]*z[2]-up[2]*z[1],up[2]*z[0]-up[0]*z[2],up[0]*z[1]-up[1]*z[0]];
  ln=Math.hypot(x[0],x[1],x[2])||1; x=x.map(v=>v/ln);
  const y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];
  const vw=[x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -(x[0]*eye[0]+x[1]*eye[1]+x[2]*eye[2]),
    -(y[0]*eye[0]+y[1]*eye[1]+y[2]*eye[2]),
    -(z[0]*eye[0]+z[1]*eye[1]+z[2]*eye[2]),1];
  const o=new Float32Array(16);
  for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s=0;
    for(let k2=0;k2<4;k2++)s+=vw[i*4+k2]*pr[k2*4+j]; o[i*4+j]=s;}
  return o;
}
function draw(){
  const dpr=Math.min(devicePixelRatio||1,2);
  const w=cv.clientWidth*dpr|0,h=cv.clientHeight*dpr|0;
  if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;}
  gl.viewport(0,0,cv.width,cv.height);
  const bg=getComputedStyle(document.documentElement).getPropertyValue('--canvas-bg').trim();
  const r=parseInt(bg.substr(1,2),16)/255,g2=parseInt(bg.substr(3,2),16)/255,b2=parseInt(bg.substr(5,2),16)/255;
  gl.clearColor(r,g2,b2,1); gl.enable(gl.DEPTH_TEST); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const m=mat();
  gl.useProgram(P); gl.bindVertexArray(vao);
  gl.uniformMatrix4fv(gl.getUniformLocation(P,'mvp'),false,m);
  gl.uniform1f(gl.getUniformLocation(P,'ps'),psz);
  gl.uniform1f(gl.getUniformLocation(P,'mode'),cmode);
  gl.drawArrays(gl.POINTS,0,n);
  if(showTr){
    gl.useProgram(L); gl.bindVertexArray(lvao);
    gl.uniformMatrix4fv(gl.getUniformLocation(L,'mvp'),false,m);
    let off=0;
    const cols=[[1.0,0.30,0.16],[1.0,0.83,0.10]];
    TRN.forEach((cnt,i)=>{gl.uniform3fv(gl.getUniformLocation(L,'col'),cols[i]);
      gl.drawArrays(gl.LINE_STRIP,off,cnt); off+=cnt;});
  }
  gl.bindVertexArray(null);
}
function loop(){draw();requestAnimationFrame(loop);}
loop(); addEventListener('resize',draw);

let drag=null;
cv.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,b:e.button};cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointerup',e=>{drag=null;});
cv.addEventListener('pointermove',e=>{
  if(!drag)return; const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
  if(drag.b===2||e.shiftKey){
    const s=dist*0.0016;
    const cy=Math.cos(yaw),sy=Math.sin(yaw);
    tgt[0]+= (sy*dx - cy*dy*0.4)*s; tgt[1]+=(-cy*dx - sy*dy*0.4)*s; tgt[2]+= dy*s*0.55;
  } else { yaw-=dx*0.006; pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*0.005)); }
  drag.x=e.clientX; drag.y=e.clientY;});
cv.addEventListener('contextmenu',e=>e.preventDefault());
cv.addEventListener('wheel',e=>{e.preventDefault();
  dist=Math.max(12,Math.min(3000,dist*Math.exp(e.deltaY*0.0012)));},{passive:false});

const VIEWS={
  plan:{yaw:-1.5708,pitch:1.45,dist:820,t:ctr},
  oblique:{yaw:-1.15,pitch:0.62,dist:760,t:ctr},
  pier25:{yaw:-1.9,pitch:0.35,dist:150,t:META.pier25},
  pier40:{yaw:-0.6,pitch:0.35,dist:150,t:META.pier40},
};
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{
  const v=VIEWS[b.dataset.view]; yaw=v.yaw;pitch=v.pitch;dist=v.dist;tgt=v.t.slice();
  document.querySelectorAll('[data-view]').forEach(o=>o.setAttribute('aria-pressed',o===b));});
document.querySelectorAll('[data-col]').forEach(b=>b.onclick=()=>{
  cmode=+b.dataset.col;
  document.querySelectorAll('[data-col]').forEach(o=>o.setAttribute('aria-pressed',o===b));});
const psEl=document.getElementById('ps');
psEl.oninput=()=>{psz=+psEl.value;document.getElementById('psv').textContent=psz.toFixed(1);};
const trB=document.querySelector('[data-tr]');
trB.onclick=()=>{showTr=!showTr;trB.setAttribute('aria-pressed',showTr);};
</script>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='maps/hudson_M4_merged')
    ap.add_argument('--voxel', type=float, default=0.55)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    xyz, inten = read_pcd_xyzi(f'{a.map}/pointcloud_map_view.pcd')
    V = a.voxel
    k = np.floor(xyz / V).astype(np.int64); k -= k.min(0)
    key = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
    _, idx = np.unique(key, return_index=True)
    P = xyz[idx].astype(np.float32); I = inten[idx].astype(np.float32)
    print(f'  {len(P):,} points at {V} m')

    z = P[:, 2]
    lo, hi = np.percentile(z, [2, 98])
    ch = cm.viridis(np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1))[:, :3]
    r = np.clip(I / np.percentile(I, 98), 0, 1) ** 0.8
    cr = cm.cividis(r)[:, :3]

    mn, mx = P.min(0), P.max(0)
    scale = (mx - mn) / 65534.0
    Q = np.round((P - mn) / scale).astype(np.uint16)

    trs, counts = [], []
    for run in ('run1', 'run2'):
        _, kk, _ = load_keyframe_poses(f'liosam/{run}_gps/transformations.pcd')
        kk = kk.astype(np.float32).copy(); kk[:, 2] += 0.8
        trs.append(kk); counts.append(len(kk))
    TRJ = np.concatenate(trs).astype(np.float32)

    meta = dict(n=int(len(Q)), mn=mn.tolist(), mx=mx.tolist(), scale=scale.tolist(),
                traj_counts=counts,
                pier40=trs[0][0].tolist(), pier25=trs[0][-1].tolist())

    html = (HTML.replace('__META__', json.dumps(meta))
                .replace('__POS__', base64.b64encode(Q.tobytes()).decode())
                .replace('__COL__', base64.b64encode((ch * 255).astype(np.uint8).tobytes()).decode())
                .replace('__REF__', base64.b64encode((cr * 255).astype(np.uint8).tobytes()).decode())
                .replace('__TRJ__', base64.b64encode(TRJ.tobytes()).decode()))
    open(a.out, 'w').write(html)
    print(f'  wrote {a.out}  ({len(html)/1e6:.1f} MB)')


if __name__ == '__main__':
    sys.exit(main())
