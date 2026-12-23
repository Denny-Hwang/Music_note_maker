// 실제 docs/app.js 를 그대로 불러, 영상 seek 만 ffmpeg 디코딩으로 바꿔 돌리는 측정기
const fs=require('fs'),vm=require('vm'),path=require('path'),{execFileSync}=require('child_process');
const {createCanvas,ImageData}=require('@napi-rs/canvas');
const [,,docs,params,...vids]=process.argv; const P=JSON.parse(params||'{}');
const FPS=10;
function mkVideo(file,meta){
  const W=meta.w,H=meta.h,sz=W*H*4,cache=new Map(),total=Math.round(meta.dur*FPS);
  const cv=createCanvas(W,H),cx=cv.getContext('2d');let cur=-1,seeks=0;
  function load(n){const c=Math.floor(n/50);if(!cache.has(c)){if(cache.size>1)cache.delete(cache.keys().next().value);
    cache.set(c,execFileSync('ffmpeg',['-v','error','-threads','1','-ss',String(c*5),'-i',file,'-frames:v','50','-f','rawvideo','-pix_fmt','rgba','-'],{maxBuffer:sz*51}));}
    return cache.get(c).subarray((n%50)*sz,(n%50+1)*sz);}
  return {__video:true,cv,videoWidth:W,videoHeight:H,duration:meta.dur,src:'x',readyState:4,
    seek(t){seeks++;const n=Math.max(0,Math.min(total-1,Math.floor(Math.min(t,meta.dur-0.05)*FPS+1e-6)));if(n!==cur){cur=n;const b=load(n);if(b.length===sz)cx.putImageData(new ImageData(new Uint8ClampedArray(b),W,H),0,0);}},
    get seeks(){return seeks}};
}
function wrapCanvas(){const c=createCanvas(1,1);const g=c.getContext.bind(c);
  c.getContext=(t,o)=>{const x=g(t,o);if(!x.__p){const d=x.drawImage.bind(x);x.drawImage=(im,...a)=>d(im&&im.__video?im.cv:im,...a);x.__p=1;}return x;};return c;}
function stub(v){return new Proxy(function(){},{get(t,k){if(k in t&&k!=='length')return t[k];if(k==='value')return v;if(k===Symbol.toPrimitive)return()=>'';if(k==='style')return {setProperty(){}};if(k==='classList')return{toggle(){},add(){},remove(){},contains(){return true}};if(k==='files')return[];if(k==='textContent'||k==='innerHTML')return '';return ()=>stub()},set(t,k,x){t[k]=x;return true}})}
const vals={'#frameInterval':String(P.interval??1),'#brightness':String(P.brightness??20),'#hashThreshold':String(P.hash??10)};
const els={};const $=s=>els[s]||(els[s]=stub(vals[s]??''));
const doc={createElement:t=>t==='canvas'?wrapCanvas():stub(),querySelector:$,querySelectorAll:()=>[],addEventListener(){},body:stub(),createTextNode:()=>stub()};
const ctx=vm.createContext({document:doc,window:{addEventListener(){}},navigator:{userAgent:''},location:{hostname:'x'},URL:{revokeObjectURL(){},createObjectURL(){return'x'}},setTimeout,clearTimeout,setInterval,clearInterval,performance,console,matchMedia:()=>({matches:false}),Uint8ClampedArray,Float64Array,Uint32Array,Math});
ctx.globalThis=ctx;
const html=fs.readFileSync(path.join(docs,'index.html'),'utf8');
for(const m of html.matchAll(/<script src="([^"?]+)[^"]*"/g)) if(!m[1].startsWith('vendor')) vm.runInContext(fs.readFileSync(path.join(docs,m[1]),'utf8'),ctx,{filename:m[1]});
vm.runInContext(`loadVideo=async f=>f; seek=async (v,t)=>v.seek(t); showResults=()=>{}; globalThis.__state=state;`,ctx);
(async()=>{for(const v of vids){const meta=JSON.parse(fs.readFileSync(v.replace('.mp4','.json')));const vid=mkVideo(v,meta);
  ctx.__state.frames=[];ctx.__v=vid;const t0=Date.now();
  await vm.runInContext('runExtraction(__v)',ctx);
  const fr=ctx.__state.frames;let res={v:path.basename(v,'.mp4'),kind:meta.kind,pages:meta.pages,out:fr.length,seeks:vid.seeks,ms:Date.now()-t0};
  if(meta.kind!=='scroll'){const seen={};let blend=0,junk=0;
    for(const f of fr){const s=meta.segs.find(s=>f.timestamp>=s.t0-1e-6&&f.timestamp<=s.t1+.0999);if(!s)blend++;else if(s.page==='t'||s.page==='e')junk++;else seen[s.page]=(seen[s.page]||0)+1;}
    res.missing=meta.pages-Object.keys(seen).length;res.dup=Object.values(seen).reduce((a,b)=>a+b-1,0);res.blend=blend;res.junk=junk;res.lost=[...Array(meta.pages).keys()].filter(i=>!seen[i]).map(i=>i+1).join(' ');}
  if(process.env.DUMP){fs.mkdirSync(process.env.DUMP,{recursive:true});fr.forEach((f,i)=>fs.writeFileSync(`${process.env.DUMP}/${res.v}_${i}_${f.timestamp}.png`,(f.canvas.toBuffer?f.canvas:f.canvas).toBuffer('image/png')))}
  console.log(JSON.stringify(res));}})().catch(e=>{console.error(e);process.exit(1)});
