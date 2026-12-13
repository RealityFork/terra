import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {publicSparseMultiMrFixture} from './terra-public-sparse-multi-mr-fixture.ts';
const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
type PendingApi=TerraStaticGlbRenderer;
const linear=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
async function capture(){const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG unavailable')),'image/png'));
 const image=await createImageBitmap(blob);try{const scratch=document.createElement('canvas');scratch.width=image.width;scratch.height=image.height;const context=scratch.getContext('2d',{willReadFrequently:true});if(!context)throw Error('2D unavailable');context.drawImage(image,0,0);
  const rgba=context.getImageData(0,0,image.width,image.height).data,pixel=(x:number,y:number)=>Array.from(rgba.slice((y*image.width+x)*4,(y*image.width+x)*4+3)).map(linear);
  return {selected:pixel(82,128),unselected:pixel(174,128)};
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
  async function normalPng(rgb:number[]){const scratch=document.createElement('canvas');scratch.width=1;scratch.height=1;const c=scratch.getContext('2d');if(!c)throw Error('2D unavailable');
   const pixels=c.createImageData(1,1);pixels.data.set([...rgb,255]);c.putImageData(pixels,0,0);
   const blob=await new Promise<Blob>((resolve,reject)=>scratch.toBlob(b=>b?resolve(b):reject(Error('normal PNG unavailable')),'image/png'));return new Uint8Array(await blob.arrayBuffer());}
  const flat=await wait(normalPng([128,128,255]),'flat normal PNG'),tilted=await wait(normalPng([255,128,128]),'tilted normal PNG');
  const opts={directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},maxSceneCpuBytes:8*1024*1024,maxSceneGpuBytes:8*1024*1024,
   worldGiBvh:{maxBytes:64*1024*1024,maxPackedBytes:1024*1024,sparseReceivers:{maxSamples:1,maxBytes:4*1024*1024,diagnosticMetallic:true},multiRange:{maxTrianglesPerRange:66,maxRanges:3,maxGpuBuffers:21}}} as const;
  const opening=createTerraStaticGlbRenderer(canvas,opts);
  try{renderer=await wait(opening,'renderer');}catch(e){retirements.push(opening.then(async r=>{await r.dispose();r.device.destroy();},()=>undefined));throw e;}
  const r=renderer;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));void r.device.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const},direction=[0,.8,.6] as const,power=8;
  const delta=(a:number[],b:number[])=>a.map((x,i)=>x-b[i]!);
  async function direct(value:number){r.render(frame,{directLights:[{kind:'directional',light:{directionToLight:direction,irradiance:[value,value,value]}}]});
   await wait(r.device.queue.onSubmittedWorkDone(),'direct fence');return wait(capture(),'direct PNG');}
  async function sparse(value:number){r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[value,value,value]});
   await wait(r.device.queue.onSubmittedWorkDone(),'sparse fence');const image=await wait(capture(),'sparse PNG');
   const diagnostic=await wait((async()=>{const end=performance.now()+5000;while(performance.now()<end){const d=r.worldGiBounceDiagnostics;
    if(d&&d.coverage!=='unknown')return d;await new Promise<void>(resolve=>setTimeout(resolve,10));}throw Error('diagnostics timeout');})(),'diagnostics');
   if(diagnostic.coverage!=='complete'||diagnostic.invalidSamples!==0)throw Error('invalid rays '+JSON.stringify(diagnostic));return image;}
  async function run(normalPng:Uint8Array){
   await wait(r.setScene(publicSparseMultiMrFixture(png,mr,{receiverMetallic:1,donorMetallic:1,normalPng})),'scene');
   const before=await direct(power),end=performance.now()+5000;
   while(true){try{await wait(r.prepareWorldGiScene(),'BVH');break;}catch(e){
    if(!/Multi-range world GI is busy or already prepared/.test(String(e))||r.worldGiStatus.state==='ready'||performance.now()>=end)throw e;
    await wait(new Promise<void>(resolve=>setTimeout(resolve,10)),'retirement retry');}}
   if(r.worldGiStatus.state!=='ready'||r.worldGiStatus.rangeCount!==3)throw Error('three-range BVH unavailable '+JSON.stringify(r.worldGiStatus));
   await wait(r.prepareWorldGiBounceGpu(),'bounce prepare');const coverage=r.worldGiSparseCoverage;
   if(!coverage||coverage.totalTriangles!==131||coverage.selectedTriangles!==1||coverage.unselectedTriangles!==130||coverage.visibleCoverage!=='unknown'||coverage.materialModel!=='lambert-base-times-one-minus-metallic'||coverage.normalModel!=='geometric-approximation'||coverage.normalMappedMaterialsIgnored!==1)
    throw Error('normal map coverage mismatch '+JSON.stringify(coverage));
   const baseline=await direct(power),image=await sparse(power),zero=await direct(0),zeroGi=await sparse(0);
   const indirect=delta(image.selected,baseline.selected),unselected=delta(image.unselected,baseline.unselected),off=delta(zeroGi.selected,zero.selected);
   if(Math.max(...delta(before.selected,baseline.selected).map(Math.abs))>.002||Math.max(...unselected.map(Math.abs),...off.map(Math.abs))>.002)
    throw Error('direct-only/off regression '+JSON.stringify({before,baseline,image,zero,zeroGi}));
   return {coverage,baseline,image,indirect,unselected,off};}
  const a=await run(flat),b=await run(tilted);
  const directDifference=delta(a.baseline.selected,b.baseline.selected),indirectDifference=delta(a.indirect,b.indirect);
  if(Math.max(...directDifference.map(Math.abs))<.01)throw Error('normal map did not visibly affect direct PBR '+JSON.stringify({a,b,directDifference}));
  if(Math.max(...a.indirect)<.003||Math.max(...b.indirect)<.003||Math.max(...indirectDifference.map(Math.abs))>.005)
   throw Error('geometric indirect changed across normal maps '+JSON.stringify({a,b,indirectDifference}));
  await wait(r.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({a,b,directDifference,indirectDifference,scope:'synthetic 131 triangles, three ranges, one selected receiver; two real receiver normal textures; indirect uses geometric normal and Lambert metallic approximation, not normal-mapped GI or Sponza'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);await Promise.allSettled(retirements);if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
