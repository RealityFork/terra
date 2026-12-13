import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {publicSparseMixedFixture} from './terra-public-sparse-mixed-fixture.ts';
const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
type PendingApi=TerraStaticGlbRenderer;
const linear=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
async function capture(){const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG unavailable')),'image/png'));
 const image=await createImageBitmap(blob);try{const scratch=document.createElement('canvas');scratch.width=image.width;scratch.height=image.height;const context=scratch.getContext('2d',{willReadFrequently:true});if(!context)throw Error('2D unavailable');context.drawImage(image,0,0);
  const rgba=context.getImageData(0,0,image.width,image.height).data,pixel=(x:number,y:number)=>Array.from(rgba.slice((y*image.width+x)*4,(y*image.width+x)*4+3)).map(linear);
  return {selected:pixel(82,128),unselected:pixel(174,128),blend:pixel(128,220),opaque:pixel(128,36),rgba:Array.from(rgba)};
 }finally{image.close();}}
async function texturePng(){const scratch=document.createElement('canvas');scratch.width=4;scratch.height=1;const c=scratch.getContext('2d');if(!c)throw Error('2D unavailable');
 const data=c.createImageData(4,1);data.data.set([128,64,32,255,64,128,64,255,192,64,128,255,32,32,32,255]);c.putImageData(data,0,0);
 const blob=await new Promise<Blob>((resolve,reject)=>scratch.toBlob(b=>b?resolve(b):reject(Error('texture PNG unavailable')),'image/png'));return new Uint8Array(await blob.arrayBuffer());}
async function mrPng(blue:number){const scratch=document.createElement('canvas');scratch.width=1;scratch.height=1;const c=scratch.getContext('2d');if(!c)throw Error('2D unavailable');
 const image=c.createImageData(1,1);image.data.set([255,128,blue,255]);c.putImageData(image,0,0);
 const blob=await new Promise<Blob>((resolve,reject)=>scratch.toBlob(b=>b?resolve(b):reject(Error('MR PNG unavailable')),'image/png'));return new Uint8Array(await blob.arrayBuffer());}
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let renderer:PendingApi|undefined,status='fail',message='';const pending=new Set<Promise<unknown>>(),retirements:Promise<unknown>[]=[],errors:string[]=[];const deadline=performance.now()+120000;
 const wait=async<T>(p:Promise<T>,label:string)=>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;const ms=deadline-performance.now();
  if(ms<=0)throw Error(label+' deadline expired');try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}};
 try{
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
  const png=await wait(texturePng(),'base PNG'),mr=await wait(mrPng(0),'MR PNG');
  const opts={directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},maxSceneCpuBytes:8*1024*1024,maxSceneGpuBytes:8*1024*1024,
   worldGiBvh:{maxBytes:64*1024*1024,maxPackedBytes:1024*1024,sparseReceivers:{maxSamples:1,maxBytes:4*1024*1024,diagnosticMetallic:true},multiRange:{maxTrianglesPerRange:66,maxRanges:4,maxGpuBuffers:28}}} as const;
  const opening=createTerraStaticGlbRenderer(canvas,opts);
  try{renderer=await wait(opening,'renderer');}catch(e){retirements.push(opening.then(async r=>{await r.dispose();r.device.destroy();},()=>undefined));throw e;}
  const r=renderer;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));void r.device.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const},direction=[0,.8,.6] as const;
  const delta=(a:number[],b:number[])=>a.map((x,i)=>x-b[i]!);
  async function direct(power:number){r.render(frame,{directLights:[{kind:'directional',light:{directionToLight:direction,irradiance:[power,power,power]}}]});
   await wait(r.device.queue.onSubmittedWorkDone(),'direct fence');return wait(capture(),'direct PNG');}
  async function sparse(power:number){r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[power,power,power]});
   await wait(r.device.queue.onSubmittedWorkDone(),'sparse fence');const image=await wait(capture(),'sparse PNG');
   const diagnostic=await wait((async()=>{const end=performance.now()+5000;while(performance.now()<end){const d=r.worldGiBounceDiagnostics;
    if(d&&d.coverage!=='unknown')return d;await new Promise<void>(resolve=>setTimeout(resolve,10));}throw Error('diagnostics timeout');})(),'diagnostics');
   if(diagnostic.coverage!=='complete'||diagnostic.invalidSamples!==0)throw Error('invalid rays '+JSON.stringify(diagnostic));return image;}
  await wait(r.setScene(publicSparseMixedFixture(png,mr)),'mixed scene');if(r.activeDrawCount!==4)throw Error('expected four original draws');
  const before=await direct(12);await wait(r.prepareWorldGiScene(),'BVH');if(r.worldGiStatus.state!=='ready')throw Error('BVH unavailable '+JSON.stringify(r.worldGiStatus));
  await wait(r.prepareWorldGiBounceGpu(),'bounce prepare');const coverage=r.worldGiSparseCoverage;
  if(!coverage||coverage.totalTriangles!==131||coverage.selectedTriangles!==1||coverage.unselectedTriangles!==130||coverage.totalOpaqueTriangles!==132||coverage.unsupportedOpaqueTriangles!==1||coverage.excludedBlendDraws!==1||coverage.visibleCoverage!=='unknown')
   throw Error('mixed coverage mismatch '+JSON.stringify(coverage));
  const after=await direct(12),image=await sparse(12),zero=await direct(0),zeroGi=await sparse(0);
  const directFrameMax=before.rgba.reduce((max,v,i)=>Math.max(max,Math.abs(v-after.rgba[i]!)),0),indirect=delta(image.selected,after.selected),unselected=delta(image.unselected,after.unselected),off=delta(zeroGi.selected,zero.selected);
  if(directFrameMax>1)throw Error('full-frame direct regression '+directFrameMax);
  const opaqueDrift=delta(image.opaque,after.opaque),blendDrift=delta(image.blend,after.blend);
  if(Math.max(...after.opaque)<.01||Math.max(...indirect)<.003||Math.max(...unselected.map(Math.abs),...off.map(Math.abs),...opaqueDrift.map(Math.abs),...blendDrift.map(Math.abs))>.002)throw Error('sparse/direct-only/BLEND/off failed '+JSON.stringify({indirect,unselected,off,opaqueDrift,blendDrift,opaque:after.opaque}));
  await wait(r.setScene(publicSparseMixedFixture(png,mr,0)),'transparent control scene');let swapRejected=false;
  try{r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[12,12,12]});}catch(e){swapRejected=/owner is not ready/i.test(String(e));}
  if(!swapRejected||r.worldGiSparseCoverage!==null)throw Error('scene swap retained old GI');
  const transparent=await direct(12),blendDelta=delta(before.blend,transparent.blend);
  if(Math.max(...blendDelta.map(Math.abs))<.01)throw Error('BLEND not visibly contributing '+JSON.stringify({blend:before.blend,transparent:transparent.blend}));
  await wait(r.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({coverage,directFrameMax,indirect,unselected,off,opaqueDrift,blendDrift,blend:before.blend,transparent:transparent.blend,blendDelta,opaque:before.opaque,swapRejected,scope:'synthetic 132 opaque triangles, one selected receiver, one double-sided direct-only opaque, one BLEND draw; not Sponza'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);await Promise.allSettled(retirements);if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
