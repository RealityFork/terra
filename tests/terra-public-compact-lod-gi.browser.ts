import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { compactLodGiFixture } from './terra-public-compact-lod-gi-fixture.ts';

const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,out=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
type Frame={viewFromWorld:Float32Array;projectionFromView:Float32Array;cameraPosition:readonly [number,number,number];timestampSeconds:number;verticalFovRadians:number;nearPlane:number;pixelTolerance:number};
type Point={kind:'point';light:{position:readonly [number,number,number];intensity:readonly [number,number,number]}};
type Combined=TerraStaticGlbRenderer;
async function capture(target:HTMLCanvasElement):Promise<Uint8ClampedArray>{
 const blob=await new Promise<Blob>((resolve,reject)=>target.toBlob(b=>b?.size?resolve(b):reject(new Error('PNG unavailable')),'image/png'));
 const bitmap=await createImageBitmap(blob);try{
  if(bitmap.width!==target.width||bitmap.height!==target.height)throw Error('capture dimensions');
  const c=document.createElement('canvas');c.width=bitmap.width;c.height=bitmap.height;
  const ctx=c.getContext('2d',{willReadFrequently:true});if(!ctx)throw Error('2D unavailable');
  ctx.drawImage(bitmap,0,0);return ctx.getImageData(0,0,c.width,c.height).data;
 }finally{bitmap.close();}
}
const linear=(v:number)=>{const x=v/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
button.addEventListener('click',()=>{
 button.disabled=true;out.dataset.state='running';out.textContent='RUNNING';
 void(async()=>{
  const pending=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[],renderers:Combined[]=[],errors:string[]=[];
  const deadline=performance.now()+120000;let state='fail',message='',cleanupPending=false;
  const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{
   if(ms<=0)throw Error(label+' deadline expired');const op=start();pending.add(op);void op.then(()=>pending.delete(op),()=>pending.delete(op));let timer=0;
   try{return await Promise.race([op,new Promise<never>((_,reject)=>timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms))]);}finally{clearTimeout(timer);}
  };
  const maxDiff=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{let max=0,changed=0;
   for(let i=0;i<a.length;i+=4){let d=0;for(let c=0;c<3;c++)d=Math.max(d,Math.abs(a[i+c]!-b[i+c]!));max=Math.max(max,d);if(d>2)changed++;}return {max,changed};};
  const region=(image:Uint8ClampedArray,x:number)=>{const sum=[0,0,0];let n=0;
   for(let y=126;y<130;y++)for(let xx=x-2;xx<x+2;xx++){const i=(y*256+xx)*4;for(let c=0;c<3;c++)sum[c]!+=linear(image[i+c]!);n++;}return sum.map(v=>v/n);};
  const subtract=(a:number[],b:number[])=>a.map((v,i)=>v-b[i]!);
  try{
   if(!navigator.gpu){state='skip';message='WebGPU unavailable';return;}
   if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){state='skip';message='No adapter';return;}
   const f=1/Math.tan(.5),near=.1,far=1000;
   const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
   const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
   const basic={viewProjectionMatrix:projection,cameraPosition:[0,0,0] as const};
   const frame:Frame={viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0],timestampSeconds:0,verticalFovRadians:1,nearPlane:near,pixelTolerance:.00001};
   const options={directLighting:'bounded' as const,gpuLod:true as const,patchGi:{radius:6,minNormalDot:-1,historyWeight:0},gpuLodPatchGi:true as const};
   const make=async(target:HTMLCanvasElement,extra:Record<string,unknown>={})=>{
    const opening=createTerraStaticGlbRenderer(target,{...options,...extra});let renderer:Combined;
    try{renderer=await wait(()=>opening,'renderer') as Combined;}catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
    renderers.push(renderer);renderer.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
    void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push(info.message);});return renderer;
   };
   const image=async(renderer:Combined,target:HTMLCanvasElement)=>{await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'frame fence');return wait(()=>capture(target),'PNG');};
   const point=(x:number,z:number):Point=>({kind:'point',light:{position:[x,0,z],intensity:[2,2,2]}});
   const all=[point(.5,-23.5),point(-1.5,-9.5),point(2.5,-9.5)],withoutLeft=[all[0]!,all[2]!];
   const reports:unknown[]=[],mixedImages:Uint8ClampedArray[]=[],sourceImages:Uint8ClampedArray[]=[];
   for(const compact of [false,true]){
    const renderer=await make(canvas,compact?{gpuLodCompaction:true}:{});
    await wait(()=>renderer.setProgrammaticScene(compactLodGiFixture(false)),'unblocked scene');
    if(renderer.patchGiStatus.state!=='ready')throw Error('GI unavailable '+JSON.stringify(renderer.patchGiStatus));
    const direct=async()=>{renderer.render(basic);return image(renderer,canvas);};
    const sourceGi=async(l?:Point[])=>{await wait(()=>renderer.renderWithPatchGi(basic,l===undefined?{}:{directLights:l}),'source GI');return image(renderer,canvas);};
    const getCombined=async(tolerance:number,l?:Point[])=>{
     const prior=renderer.gpuLodDiagnostics;let sample:typeof renderer.gpuLodDiagnostics=null;
     for(let i=0;i<120&&!sample;i++){
      const result=await wait(()=>renderer.renderWithGpuLodAndPatchGi({...frame,timestampSeconds:i/60,pixelTolerance:tolerance},l===undefined?{}:{directLights:l}),'LOD GI');
      if(result.mode!=='gpu-indirect-gi'||result.occluderDepthMode!=='disabled'||(compact?result.compacted!==true:result.compacted===true))
       throw Error('Unexpected combined path '+JSON.stringify(result));
      await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'indirect fence');await wait(()=>new Promise<void>(r=>setTimeout(r,0)),'diagnostics');
      const d=renderer.gpuLodDiagnostics;if(d?.state==='available'&&d.frameId!==undefined&&
        (prior?.state!=='available'||d.sceneGeneration!==prior.sceneGeneration||d.frameId!==prior.frameId))sample=d;
     }
     if(!sample||sample.state!=='available'||!sample.submittedTriangleInstances)throw Error('Missing fresh indirect '+JSON.stringify(sample));
     return sample;
    };
    const directSource=await direct(),giSource=await sourceGi(),noLight=await sourceGi([]);
    if(maxDiff(giSource,noLight).changed<50)throw Error('Scene light produced no visible GI/direct signal');
    const source=await getCombined(.00001),sourceImage=await image(renderer,canvas),sourceParity=maxDiff(giSource,sourceImage);
    if(sourceParity.changed)throw Error('Source GI parity failed '+JSON.stringify(sourceParity));
    const mixed=await getCombined(5),mixedImage=await image(renderer,canvas);
    if((mixed.visibleInstanceCount??0)>=8||(mixed.visibleInstanceCount??0)<6||
       (mixed.visibleInstancesByLevel?.[0]??0)<1||!mixed.visibleInstancesByLevel?.slice(1).some(n=>n>0)||
       (mixed.submittedTriangleInstances??Infinity)>=(source.submittedTriangleInstances??0))
      throw Error('Expected visible mixed buckets and culled instances '+JSON.stringify({source,mixed}));
    const without=await getCombined(5,withoutLeft),withoutImage=await image(renderer,canvas);
    const mixedOff=await getCombined(5,[]),mixedOffImage=await image(renderer,canvas);
    if(maxDiff(mixedImage,mixedOffImage).changed<50)throw Error('Compacted scene ignores lights');
    const sensitivity=subtract(region(mixedImage,81),region(withoutImage,81));
    if(Math.max(...sensitivity)<.002)throw Error('Per-instance light control missing '+JSON.stringify(sensitivity));
    const directMode=await wait(()=>renderer.renderWithGpuLod({...frame,pixelTolerance:5}),'mixed direct LOD');
    if(directMode.mode!=='gpu-indirect'||(compact?directMode.compacted!==true:directMode.compacted===true))throw Error('Direct LOD mode '+JSON.stringify(directMode));
    const mixedDirect=await image(renderer,canvas);
    const bounces=[81,128,175].map(x=>subtract(region(mixedImage,x),region(mixedDirect,x)));
    if(bounces.some(b=>Math.max(...b)<.001))throw Error('Per-instance reduced/source GI missing '+JSON.stringify(bounces));
    await wait(()=>renderer.setProgrammaticScene(compactLodGiFixture(true)),'blocked scene');
    const blocked=await getCombined(5),blockedImage=await image(renderer,canvas);
    if((blocked.visibleInstanceCount??0)>=9||(blocked.visibleInstanceCount??0)<7||
       !blocked.visibleInstancesByLevel?.slice(1).some(n=>n>0))throw Error('Blocked sparse mixed selection missing '+JSON.stringify(blocked));
    const blockedDirectMode=await wait(()=>renderer.renderWithGpuLod({...frame,pixelTolerance:5}),'blocked direct');
    if(blockedDirectMode.mode!=='gpu-indirect')throw Error('Blocked direct unavailable');
    const blockedDirect=await image(renderer,canvas),blockedBounce=subtract(region(blockedImage,81),region(blockedDirect,81));
    const blockerDelta=Math.max(...subtract(bounces[0]!,blockedBounce).map(Math.abs));
    if(blockerDelta<.001)throw Error('Source occluder did not affect GI '+JSON.stringify({bounces,blockedBounce,blockerDelta}));
    sourceImages.push(sourceImage);mixedImages.push(mixedImage);
    reports.push({compact,source,mixed,without,mixedOff,blocked,sourceParity,sensitivity,bounces,blockedBounce,blockerDelta,
      sourceDirectContrast:maxDiff(directSource,giSource)});
     await wait(() => renderer.dispose(), 'release canvas for next mode');
   }
   const sourceParity=maxDiff(sourceImages[0]!,sourceImages[1]!),mixedParity=maxDiff(mixedImages[0]!,mixedImages[1]!);
   if(sourceParity.changed||mixedParity.changed)throw Error('Legacy/compact parity failed '+JSON.stringify({sourceParity,mixedParity}));
   const fallbackCanvas=document.createElement('canvas');fallbackCanvas.width=fallbackCanvas.height=256;
   const fallback=await make(fallbackCanvas,{gpuLodCompaction:true,maxGpuLodBytes:1});
   await wait(()=>fallback.setProgrammaticScene(compactLodGiFixture(false)),'fallback scene');
   await wait(()=>fallback.renderWithPatchGi(basic,{}),'fallback source GI');
   const reference=await image(fallback,fallbackCanvas);
   const fallbackResult=await wait(()=>fallback.renderWithGpuLodAndPatchGi(frame,{}),'budget fallback');
   if(fallbackResult.mode!=='gi-fallback'||!/budget|limit/i.test(fallbackResult.reason??''))throw Error('Expected GI budget fallback '+JSON.stringify(fallbackResult));
   const fallbackParity=maxDiff(reference,await image(fallback,fallbackCanvas));if(fallbackParity.changed)throw Error('GI fallback changed source result');
   await wait(()=>new Promise<void>(r=>setTimeout(r,0)),'GPU errors');if(errors.length)throw Error(errors.join(' | '));
   state='pass';message=JSON.stringify({reports,sourceParity,mixedParity,fallbackResult,fallbackParity,
    scope:'one synthetic sparse mixed-depth static scene; actual compact map is not exposed, PNG after fence; reduced GI approximate, no general quality/performance claim'},null,2);
  }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU '+errors.join(' | '):'');}
  finally{
   for(const r of renderers)retirements.push(()=>r.dispose());
   const cleanup=settleLongBenchmarkCleanup([...pending],retirements,()=>{for(const r of renderers)r.device.destroy();});
   let timedOut=false;try{await wait(()=>cleanup,'cleanup',5000);}catch(error){state='fail';cleanupPending=true;timedOut=/timed out/.test(String(error));message+=' Cleanup '+String(error);}
   const publish=()=>{out.dataset.state=state;out.textContent=state.toUpperCase()+': '+message;};publish();button.disabled=cleanupPending;
   if(timedOut)void cleanup.then(()=>{message+=' Late cleanup complete';publish();button.disabled=false;},e=>{message+=' Late cleanup failed '+String(e);publish();});
  }
 })();
});
