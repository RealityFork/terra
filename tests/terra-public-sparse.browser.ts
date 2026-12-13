import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {publicSparseFixture} from './terra-public-sparse-fixture.ts';
const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
type PendingApi=TerraStaticGlbRenderer;
const linear=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
async function capture(){const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG unavailable')),'image/png'));
 const image=await createImageBitmap(blob);try{const scratch=document.createElement('canvas');scratch.width=image.width;scratch.height=image.height;const context=scratch.getContext('2d',{willReadFrequently:true});if(!context)throw Error('2D unavailable');context.drawImage(image,0,0);
  const rgba=context.getImageData(0,0,image.width,image.height).data,pixel=(x:number,y:number)=>Array.from(rgba.slice((y*image.width+x)*4,(y*image.width+x)*4+3)).map(linear);
  return {selected:pixel(82,128),unselected:pixel(174,128)};
 }finally{image.close();}}
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let renderer:PendingApi|undefined,status='fail',message='';const pending=new Set<Promise<unknown>>(),retirements:Promise<unknown>[]=[],errors:string[]=[];const deadline=performance.now()+60000;
 const wait=async<T>(p:Promise<T>,label:string)=>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;const ms=deadline-performance.now();
  if(ms<=0)throw Error(label+' deadline expired');try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}};
 try{
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
  const opts={directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},maxSceneCpuBytes:8*1024*1024,maxSceneGpuBytes:8*1024*1024,
   worldGiBvh:{maxBytes:64*1024*1024,maxPackedBytes:1024*1024,sparseReceivers:{maxSamples:1,maxBytes:4*1024*1024}}} as const;
  const opening=createTerraStaticGlbRenderer(canvas,opts);
  try{renderer=await wait(opening,'renderer') as PendingApi;}catch(e){retirements.push(opening.then(async r=>{await r.dispose();r.device.destroy();},()=>undefined));throw e;}
  const r=renderer;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));void r.device.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  await wait(r.setScene(publicSparseFixture()),'GLB scene');if(r.activeDrawCount!==1)throw Error('expected one original indexed draw');
  const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const},direction=[0,.8,.6] as const;
  async function direct(power:number){r.render(frame,{directLights:[{kind:'directional',light:{directionToLight:direction,irradiance:[power,power,power]}}]});
   await wait(r.device.queue.onSubmittedWorkDone(),'direct fence');return wait(capture(),'direct PNG');}
  async function sparse(power:number){r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[power,power,power]});
   await wait(r.device.queue.onSubmittedWorkDone(),'sparse fence');return wait(capture(),'sparse PNG');}
  const before=await direct(4);await wait(r.prepareWorldGiScene(),'BVH');if(r.worldGiStatus.state!=='ready')throw Error('BVH unavailable');
  await wait(r.prepareWorldGiBounceGpu(),'sparse prepare');const coverage=r.worldGiSparseCoverage;
  if(!coverage||coverage.totalTriangles!==130||coverage.selectedTriangles!==1||coverage.unselectedTriangles!==129||coverage.visibleCoverage!=='unknown')throw Error('unexpected sparse coverage '+JSON.stringify(coverage));
  const after=await direct(4),on=await sparse(4),directOff=await direct(0),off=await sparse(0);
  const delta=(a:number[],b:number[])=>a.map((x,i)=>x-b[i]!);
  const selectedDelta=delta(on.selected,after.selected),unselectedDelta=delta(on.unselected,after.unselected);
  const directDrift=[...delta(before.selected,after.selected),...delta(before.unselected,after.unselected)];
  const offDrift=[...delta(off.selected,directOff.selected),...delta(off.unselected,directOff.unselected)];
  if(Math.max(...before.selected,...before.unselected)<.02||Math.max(...directDrift.map(Math.abs))>.002)throw Error('direct frame regression '+JSON.stringify({before,after,directDrift}));
  if(Math.max(...selectedDelta)<.01||Math.max(...unselectedDelta.map(Math.abs))>.002||Math.max(...offDrift.map(Math.abs))>.002)
   throw Error('sparse selected/direct-only control failed '+JSON.stringify({before,after,on,directOff,off,selectedDelta,unselectedDelta,offDrift}));
  await wait(r.setScene(publicSparseFixture()),'scene replacement');let replacementRejected=false;
  try{r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[4,4,4]});}catch(e){replacementRejected=/owner is not ready/i.test(String(e));}
  if(!replacementRejected||r.worldGiSparseCoverage!==null)throw Error('scene replacement retained stale sparse owner');
  const replacementDirect=await direct(4),replacementDrift=[...delta(before.selected,replacementDirect.selected),...delta(before.unselected,replacementDirect.unselected)];
  if(Math.max(...replacementDrift.map(Math.abs))>.002)throw Error('replacement direct frame changed '+JSON.stringify(replacementDrift));
  await wait(r.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({replacementRejected,replacementDirect,replacementDrift,coverage,before,after,on,directOff,off,selectedDelta,unselectedDelta,directDrift,offDrift,scope:'synthetic 130-triangle GLB; one selected receiver, one direct-only ROI, PNG→linear; no visible coverage, quality or performance claim'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);await Promise.allSettled(retirements);if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
