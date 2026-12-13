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
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}const png=await wait(texturePng(),'texture PNG'),mr0=await wait(mrPng(0),'MR zero'),mr128=await wait(mrPng(128),'MR half'),mr255=await wait(mrPng(255),'MR full');
  const opts={directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},maxSceneCpuBytes:8*1024*1024,maxSceneGpuBytes:8*1024*1024,
   worldGiBvh:{maxBytes:64*1024*1024,maxPackedBytes:1024*1024,sparseReceivers:{maxSamples:1,maxBytes:4*1024*1024,diagnosticMetallic:true},multiRange:{maxTrianglesPerRange:66,maxRanges:3,maxGpuBuffers:21}}} as const;
  const opening=createTerraStaticGlbRenderer(canvas,opts);
  try{renderer=await wait(opening,'renderer') as PendingApi;}catch(e){retirements.push(opening.then(async r=>{await r.dispose();r.device.destroy();},()=>undefined));throw e;}
  const r=renderer,readCoverage=()=>r.worldGiSparseCoverage;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));void r.device.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  await wait(r.setScene(publicSparseMultiMrFixture(png,mr0,{receiverMetallic:1,donorMetallic:1})),'GLB scene');if(r.activeDrawCount!==2)throw Error('expected two original textured indexed draws');
  const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const},direction=[0,.8,.6] as const;
  async function direct(power:number){r.render(frame,{directLights:[{kind:'directional',light:{directionToLight:direction,irradiance:[power,power,power]}}]});
   await wait(r.device.queue.onSubmittedWorkDone(),'direct fence');return wait(capture(),'direct PNG');}
  async function sparse(power:number){r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[power,power,power]});
   await wait(r.device.queue.onSubmittedWorkDone(),'sparse fence');const image=await wait(capture(),'sparse PNG');
   const diagnostic=await wait((async()=>{const end=performance.now()+5000;while(performance.now()<end){const value=r.worldGiBounceDiagnostics;
    if(value&&value.coverage!=='unknown')return value;await new Promise<void>(resolve=>setTimeout(resolve,10));}throw Error('sparse diagnostics timeout');})(),'sparse diagnostics');
   if(diagnostic.coverage!=='complete'||diagnostic.invalidSamples!==0)throw Error('sparse invalid rays '+JSON.stringify(diagnostic));return image;}
  const before=await direct(12);await wait(r.prepareWorldGiScene(),'BVH');if(r.worldGiStatus.state!=='ready'||r.worldGiStatus.rangeCount!==3)throw Error('three-range BVH unavailable '+JSON.stringify(r.worldGiStatus));
  await wait(r.prepareWorldGiBounceGpu(),'sparse prepare');const coverage=readCoverage();
  if(!coverage||coverage.totalTriangles!==131||coverage.selectedTriangles!==1||coverage.unselectedTriangles!==130||coverage.visibleCoverage!=='unknown'||coverage.materialModel!=='lambert-base-times-one-minus-metallic'||coverage.normalModel!=='geometric-approximation')throw Error('unexpected sparse coverage '+JSON.stringify(coverage));
  const after=await direct(12),on=await sparse(12),directOff=await direct(0),off=await sparse(0);
  const delta=(a:number[],b:number[])=>a.map((x,i)=>x-b[i]!);
  const selectedDelta=delta(on.selected,after.selected),unselectedDelta=delta(on.unselected,after.unselected);
  const directDrift=[...delta(before.selected,after.selected),...delta(before.unselected,after.unselected)];
  const offDrift=[...delta(off.selected,directOff.selected),...delta(off.unselected,directOff.unselected)];
  if(Math.max(...before.selected,...before.unselected)<.02||Math.max(...directDrift.map(Math.abs))>.002)throw Error('direct frame regression '+JSON.stringify({before,after,directDrift}));
  if(Math.max(...selectedDelta)<.003||Math.max(...unselectedDelta.map(Math.abs))>.002||Math.max(...offDrift.map(Math.abs))>.002)
   throw Error('sparse selected/direct-only control failed '+JSON.stringify({before,after,on,directOff,off,selectedDelta,unselectedDelta,offDrift}));
  await wait(r.setScene(publicSparseMultiMrFixture(png,mr0,{receiverMetallic:1,donorMetallic:1,blocked:true})),'blocker scene');let replacementRejected=false;
  try{r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[12,12,12]});}catch(e){replacementRejected=/owner is not ready/i.test(String(e));}
  if(!replacementRejected||r.worldGiSparseCoverage!==null)throw Error('scene replacement retained stale sparse owner');
  async function prepareAgain(){const end=performance.now()+5000;
  while(true){try{await wait(r.prepareWorldGiScene(),'replacement BVH');break;}catch(e){
   if(!/Multi-range world GI is busy or already prepared/.test(String(e))||r.worldGiStatus.state==='ready'||performance.now()>=end)throw e;
   await wait(new Promise<void>(resolve=>setTimeout(resolve,10)),'multi-range retirement retry');
  }}
  if(r.worldGiStatus.state!=='ready'||r.worldGiStatus.rangeCount!==3)throw Error('blocked three-range BVH unavailable');
  await wait(r.prepareWorldGiBounceGpu(),'replacement sparse prepare');}
  const blockedDirect=await direct(12);await prepareAgain();const blockedCoverage=readCoverage();
  if(!blockedCoverage||blockedCoverage.totalTriangles!==131||blockedCoverage.selectedTriangles!==1||blockedCoverage.unselectedTriangles!==130)throw Error('blocked coverage '+JSON.stringify(blockedCoverage));
  const blocked=await sparse(12),blockedDelta=delta(blocked.selected,blockedDirect.selected),blockedUnselected=delta(blocked.unselected,blockedDirect.unselected);
  if(Math.max(...selectedDelta.map((v,i)=>v-blockedDelta[i]!))<.003||Math.max(...blockedUnselected.map(Math.abs))>.002)
   throw Error('second-range blocker control failed '+JSON.stringify({selectedDelta,blockedDelta,blockedUnselected}));
  async function metallicCase(mr:Uint8Array,receiverMetallic:number,donorMetallic:number){
   await wait(r.setScene(publicSparseMultiMrFixture(png,mr,{receiverMetallic,donorMetallic})),'metallic scene');
   const baseline=await direct(12);await prepareAgain();const image=await sparse(12);
   const indirect=delta(image.selected,baseline.selected),directOnly=delta(image.unselected,baseline.unselected);
   if(Math.max(...directOnly.map(Math.abs))>.002)throw Error('metallic altered unselected indirect '+JSON.stringify(directOnly));
   return {baseline,image,indirect,directOnly};
  }
  const donorMetal=await metallicCase(mr255,0,1),receiverMetal=await metallicCase(mr255,1,0),bothHalf=await metallicCase(mr128,1,1);
  for(const [label,value] of [['donor',donorMetal],['receiver',receiverMetal]] as const)
   if(Math.max(...value.indirect.map(Math.abs))>.003)throw Error(label+' fully metallic diffuse was not suppressed '+JSON.stringify(value));
  const half=(1-128/255)**2;
  if(Math.max(...bothHalf.indirect)<.001||selectedDelta.some((value,i)=>Math.abs(bothHalf.indirect[i]!-value*half)>.004))
   throw Error('linear MR blue attenuation mismatch '+JSON.stringify({selectedDelta,bothHalf,half}));
  await wait(r.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  await wait(r.dispose(),'first renderer disposal');r.device.destroy();renderer=undefined;
  const incompleteOptions={...opts,worldGiBvh:{...opts.worldGiBvh,multiRange:{maxTrianglesPerRange:66,maxRanges:2,maxGpuBuffers:14}}};
  const incompleteOpening=createTerraStaticGlbRenderer(canvas,incompleteOptions);
  try{renderer=await wait(incompleteOpening,'incomplete renderer');}catch(e){retirements.push(incompleteOpening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw e;}
  const limited=renderer;await wait(limited.setScene(publicSparseMultiMrFixture(png,mr0,{receiverMetallic:1,donorMetallic:1})),'incomplete scene');let incompleteRejected=false;
  try{await wait(limited.prepareWorldGiScene(),'incomplete BVH');}catch(e){incompleteRejected=/incomplete world GI geometry coverage/i.test(String(e));}
  if(!incompleteRejected||limited.worldGiStatus.state!=='unavailable'||!/incomplete world GI geometry coverage/i.test(limited.worldGiStatus.reason??''))
   throw Error('incomplete coverage was not rejected '+JSON.stringify(limited.worldGiStatus));
  status='pass';message=JSON.stringify({donorMetal,receiverMetal,bothHalf,incompleteRejected,replacementRejected,blockedCoverage,blockedDirect,blocked,blockedDelta,blockedUnselected,coverage,before,after,on,directOff,off,selectedDelta,unselectedDelta,directDrift,offDrift,scope:'synthetic 131-triangle GLB, three ranges, two textured materials, diagnostic metallic blue; geometric normals, Lambert diffuse approximation; not full PBR or Sponza'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);await Promise.allSettled(retirements);if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
