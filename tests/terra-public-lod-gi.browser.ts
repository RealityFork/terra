import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { lodGiFixture } from './terra-public-lod-gi-fixture.ts';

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
   for(let y=124;y<132;y++)for(let xx=x-4;xx<x+4;xx++){const i=(y*256+xx)*4;for(let c=0;c<3;c++)sum[c]!+=linear(image[i+c]!);n++;}return sum.map(v=>v/n);};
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
   const lights=(x:number,z:number):Point[]=>[{kind:'point',light:{position:[x,0,z],intensity:[2,2,2]}}];
   const nearLeft=lights(-1,-17),nearRight=lights(4,-17),moved=lights(-1,-13),off:Point[]=[];
   const renderer=await make(canvas);await wait(()=>renderer.setProgrammaticScene(lodGiFixture(false)),'unblocked scene');
   if(renderer.patchGiStatus.state!=='ready')throw Error('GI unavailable '+JSON.stringify(renderer.patchGiStatus));
   const direct=async(l:Point[])=>{renderer.render(basic,{directLights:l});return image(renderer,canvas);};
   const sourceGi=async(l:Point[])=>{await wait(()=>renderer.renderWithPatchGi(basic,{directLights:l}),'source GI');return image(renderer,canvas);};
   const getCombined=async(tolerance:number,l:Point[],minFrame?:number)=>{
    const prior=renderer.gpuLodDiagnostics;let sample:typeof renderer.gpuLodDiagnostics=null;
    for(let i=0;i<120&&!sample;i++){
     const result=await wait(()=>renderer.renderWithGpuLodAndPatchGi({...frame,timestampSeconds:i/60,pixelTolerance:tolerance},{directLights:l}),'LOD GI');
     if(result.mode!=='gpu-indirect-gi')throw Error('LOD GI unavailable '+JSON.stringify(result));
     await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'indirect fence');await wait(()=>new Promise<void>(r=>setTimeout(r,0)),'diagnostics');
     const d=renderer.gpuLodDiagnostics;if(d?.state==='available'&&d.frameId!==undefined&&
      (prior?.state!=='available'||d.sceneGeneration!==prior.sceneGeneration||d.frameId!==prior.frameId)&&
      (minFrame===undefined||d.frameId>minFrame||d.sceneGeneration!==prior?.sceneGeneration))sample=d;
    }
    if(!sample||sample.state!=='available'||!sample.submittedTriangleInstances)throw Error('Missing indirect '+JSON.stringify(sample));
    return sample;
   };
   const offD=await direct(off),offG=await sourceGi(off);
   if(maxDiff(offD,offG).changed)throw Error('No-light GI mismatch');
   const leftD=await direct(nearLeft),leftG=await sourceGi(nearLeft);
   const rightD=await direct(nearRight),rightG=await sourceGi(nearRight);
   const movedD=await direct(moved),movedG=await sourceGi(moved);
   const leftBounce=subtract(region(leftG,93),region(leftD,93)),rightBounce=subtract(region(rightG,160),region(rightD,160));
   const movedBounce=subtract(region(movedG,93),region(movedD,93));
   if(Math.max(...leftBounce)<.002||Math.max(...rightBounce)<.002||Math.max(...leftBounce)-Math.max(...movedBounce)<.001)
    throw Error('Both instance bounce/light control failed '+JSON.stringify({leftBounce,rightBounce,movedBounce}));
   const source=await getCombined(.00001,nearLeft);
   if(source.visibleInstanceCount!==4||source.visibleInstancesByLevel?.[0]!==4||source.visibleInstancesByLevel.slice(1).some(v=>v!==0))
    throw Error('Expected all four source instances '+JSON.stringify(source));
   const sourceImage=await image(renderer,canvas),sourceParity=maxDiff(leftG,sourceImage);
   if(sourceParity.changed)throw Error('Source GI/indirect parity failed '+JSON.stringify(sourceParity));
   const reduced=await getCombined(2000,nearLeft,source.frameId),reducedImage=await image(renderer,canvas);
   if(reduced.visibleInstanceCount!==4||(reduced.visibleInstancesByLevel?.[0]??0)<2||
      !reduced.visibleInstancesByLevel?.slice(1).some(v=>v>0)||(reduced.submittedTriangleInstances??Infinity)>=(source.submittedTriangleInstances??0))
    throw Error('No actual reduced indirect '+JSON.stringify({source,reduced}));
   // The scene point light equals nearLeft; both frames use the same reduced geometry.
   const reducedDirectMode=await wait(()=>renderer.renderWithGpuLod({...frame,pixelTolerance:2000}),'reduced direct LOD');
   if(reducedDirectMode.mode!=='gpu-indirect')throw Error('Reduced direct LOD unavailable '+JSON.stringify(reducedDirectMode));
   const reducedDirect=await image(renderer,canvas),reducedBounce=subtract(region(reducedImage,93),region(reducedDirect,93));
   if(Math.max(...reducedBounce)<.002)throw Error('Reduced GI contribution not visible against direct LOD '+JSON.stringify(reducedBounce));
   const reducedOff=await getCombined(2000,off,reduced.frameId);const reducedOffImage=await image(renderer,canvas);
   if(maxDiff(reducedImage,reducedOffImage).changed<30)throw Error('Reduced indirect did not respond to light');
   await wait(()=>renderer.setProgrammaticScene(lodGiFixture(true)),'blocked scene');
   const blockedD=await direct(nearLeft),blockedG=await sourceGi(nearLeft);
   const blockedBounce=subtract(region(blockedG,93),region(blockedD,93));
   const blockerDelta=Math.max(...subtract(leftBounce,blockedBounce).map(Math.abs));
   if(blockerDelta<.001)throw Error('Occluder did not affect isolated bounce '+JSON.stringify({leftBounce,blockedBounce,blockerDelta}));
   const blockedSource=await getCombined(.00001,nearLeft);
   if(blockedSource.visibleInstanceCount!==5||blockedSource.visibleInstancesByLevel?.[0]!==5||
      blockedSource.submittedTriangleInstances!==(source.submittedTriangleInstances??0)+1)
     throw Error('Source-only blocker absent from indirect '+JSON.stringify({source,blockedSource}));
   const blockedReduced=await getCombined(2000,nearLeft,blockedSource.frameId),blockedReducedImage=await image(renderer,canvas);
   if(blockedReduced.visibleInstanceCount!==5||(blockedReduced.visibleInstancesByLevel?.[0]??0)<3||
      !blockedReduced.visibleInstancesByLevel?.slice(1).some(v=>v>0)||
      (blockedReduced.submittedTriangleInstances??Infinity)>=(blockedSource.submittedTriangleInstances??0))
     throw Error('Blocked scene lacks reduced grids or source-only neighbors '+JSON.stringify(blockedReduced));
   const blockedDirectMode=await wait(()=>renderer.renderWithGpuLod({...frame,pixelTolerance:2000}),'blocked direct LOD');
   if(blockedDirectMode.mode!=='gpu-indirect')throw Error('Blocked direct LOD unavailable');
   const blockedReducedDirect=await image(renderer,canvas);
   const blockedReducedBounce=subtract(region(blockedReducedImage,93),region(blockedReducedDirect,93));
   const reducedBlockerDelta=Math.max(...subtract(reducedBounce,blockedReducedBounce).map(Math.abs));
   if(reducedBlockerDelta<.001)throw Error('Occluder did not affect reduced isolated bounce '+JSON.stringify({reducedBounce,blockedReducedBounce,reducedBlockerDelta}));
   const before=await sourceGi(nearLeft),bad=lodGiFixture(true);bad.meshes[0]!.indices[0]=999999;
   let rejected=false;try{await wait(()=>renderer.setProgrammaticScene(bad),'bad scene');}catch(error){if(/timed out|deadline expired/.test(String(error)))throw error;rejected=true;}
   if(!rejected||maxDiff(before,await sourceGi(nearLeft)).changed)throw Error('Invalid scene failed rollback');
   const fallbackCanvas=document.createElement('canvas');fallbackCanvas.width=fallbackCanvas.height=256;
   const fallback=await make(fallbackCanvas,{maxGpuLodBytes:1});
   await wait(()=>fallback.setProgrammaticScene(lodGiFixture(false)),'fallback scene');
   await wait(()=>fallback.renderWithPatchGi(basic,{directLights:nearLeft}),'fallback source GI');
   const reference=await image(fallback,fallbackCanvas);
   const fallbackResult=await wait(()=>fallback.renderWithGpuLodAndPatchGi(frame,{directLights:nearLeft}),'budget fallback');
   if(fallbackResult.mode!=='gi-fallback'||!/budget|limit/i.test(fallbackResult.reason??''))throw Error('Expected GI budget fallback '+JSON.stringify(fallbackResult));
   const fallbackParity=maxDiff(reference,await image(fallback,fallbackCanvas));if(fallbackParity.changed)throw Error('GI fallback changed source result');
   const shadowFixture=()=>{
    const fixture=lodGiFixture(true);
    return {...fixture,materials:[...fixture.materials!,{emissiveFactor:[.1,.3,.8] as const}],
      meshBindings:fixture.meshBindings.map(binding=>binding.meshIndex===1?{...binding,materialIndex:2}:binding)};
   };
   const shadowOptions={directionalShadow:{mapSize:256},directionalShadowFilter:'receiver-plane-pcf' as const};
   const sun={direction:[-1.1,.35,1] as const,radiance:[1.8,1.6,1.4] as const};
   const sunLight={kind:'directional' as const,light:{directionToLight:sun.direction,irradiance:sun.radiance}};
   const shadowCanvas=document.createElement('canvas');shadowCanvas.width=shadowCanvas.height=256;
   const shadowed=await make(shadowCanvas,shadowOptions);
   await wait(()=>shadowed.setProgrammaticScene(shadowFixture()),'shadow and GI scene');
   const shadowFrame={...frame,pixelTolerance:2000};
   const drawSun=async(target:Combined,output:HTMLCanvasElement,drawFrame:Frame,withShadow:boolean)=>{
    const options=withShadow?{directionalShadow:sun,directLights:[]}:{directLights:[sunLight]};
    const result=await wait(()=>target.renderWithGpuLodAndPatchGi(drawFrame,options),'sun and GI frame');
    return {result,pixels:await image(target,output)};
   };
   const unshadowed=await drawSun(shadowed,shadowCanvas,shadowFrame,false);
   const combined=await drawSun(shadowed,shadowCanvas,shadowFrame,true);
   if(combined.result.mode!=='gpu-indirect-gi'||combined.result.shadowCasterGeometry!=='source')
    throw Error('GI + LOD + shadow unavailable '+JSON.stringify(combined.result));
   const shadowOnly=await wait(()=>shadowed.renderWithGpuLodAndDirectionalShadow(shadowFrame,sun),'sun without GI');
   if(shadowOnly.mode!=='gpu-indirect-shadow')throw Error('Missing shadow control '+JSON.stringify(shadowOnly));
   const shadowOnlyPixels=await image(shadowed,shadowCanvas);
   let darkened=0,indirectInShadow=0;
   for(let i=0;i<combined.pixels.length;i+=4){
    if(unshadowed.pixels[i]!-combined.pixels[i]!<=12)continue;
    darkened++;
    if(combined.pixels[i+2]!-shadowOnlyPixels[i+2]!>4)indirectInShadow++;
   }
   if(darkened<15||indirectInShadow<8)throw Error('Shadow or indirect in shadow missing '+JSON.stringify({darkened,indirectInShadow}));
   const noSun={...sun,radiance:[0,0,0] as const};
   await wait(()=>shadowed.renderWithGpuLodAndPatchGi(shadowFrame,{directLights:nearLeft}),'point light control');
   const pointOnly=await image(shadowed,shadowCanvas);
   await wait(()=>shadowed.renderWithGpuLodAndPatchGi(shadowFrame,{directLights:nearLeft,directionalShadow:noSun}),'point and zero-power sun');
   const pointParity=maxDiff(pointOnly,await image(shadowed,shadowCanvas));
   if(pointParity.changed)throw Error('Sun visibility incorrectly occludes the point light '+JSON.stringify(pointParity));
   let shadowLod:Combined['gpuLodDiagnostics'] = null;
   for(let index=0;index<55;index++){
    const result=await wait(()=>shadowed.renderWithGpuLodAndPatchGi(shadowFrame,{directionalShadow:sun,directLights:[]}),'sample shadowed LOD');
    if(result.mode!=='gpu-indirect-gi'||result.shadowCasterGeometry!=='source')throw Error('Shadowed LOD sample fell back');
    await wait(()=>shadowed.device.queue.onSubmittedWorkDone(),'shadowed indirect fence');
    await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'shadowed LOD diagnostics');
    const sample=shadowed.gpuLodDiagnostics;
    if(sample?.state==='available'&&sample.visibleInstancesByLevel?.slice(1).some(value=>value>0)){
     shadowLod=sample;break;
    }
   }
   if(!shadowLod)throw Error('Combined frame did not draw a reduced level');
   const stableShadow=await drawSun(shadowed,shadowCanvas,frame,true);
   const lowCanvas=document.createElement('canvas');lowCanvas.width=lowCanvas.height=256;
   const lowBudget=await make(lowCanvas,{...shadowOptions,maxGpuLodBytes:1});
   await wait(()=>lowBudget.setProgrammaticScene(shadowFixture()),'shadow fallback scene');
   const shadowFallback=await drawSun(lowBudget,lowCanvas,frame,true);
   const shadowFallbackParity=maxDiff(stableShadow.pixels,shadowFallback.pixels);
   if(shadowFallback.result.mode!=='gi-fallback'||shadowFallback.result.shadowCasterGeometry!=='source'||shadowFallbackParity.changed)
    throw Error('Shadow and GI fallback mismatch '+JSON.stringify({result:shadowFallback.result,shadowFallbackParity}));
   const hdrCanvas=document.createElement('canvas');hdrCanvas.width=hdrCanvas.height=256;
   const compact=await make(hdrCanvas,{...shadowOptions,gpuLodCompaction:true,outputColor:'hdr-reinhard'});
   await wait(()=>compact.setProgrammaticScene(shadowFixture()),'HDR compact shadow and GI scene');
   const hdrWithout=await drawSun(compact,hdrCanvas,shadowFrame,false),hdrWith=await drawSun(compact,hdrCanvas,shadowFrame,true);
   const hdrShadow=maxDiff(hdrWithout.pixels,hdrWith.pixels);
   if(hdrWith.result.mode!=='gpu-indirect-gi'||!hdrWith.result.compacted||hdrWith.result.shadowCasterGeometry!=='source'||hdrShadow.changed<15)
    throw Error('HDR compact shadow missing '+JSON.stringify({result:hdrWith.result,hdrShadow}));
   await wait(()=>new Promise<void>(r=>setTimeout(r,0)),'GPU errors');if(errors.length)throw Error(errors.join(' | '));
   state='pass';message=JSON.stringify({source,reduced,reducedOff,sourceParity,leftBounce,rightBounce,movedBounce,reducedBounce,blockedBounce,blockerDelta,blockedSource,blockedReduced,blockedReducedBounce,reducedBlockerDelta,fallbackResult,fallbackParity,
    directionalShadow:{darkened,indirectInShadow,pointParity,shadowLod,shadowFallbackParity,hdrShadow},
    scope:'one synthetic static scene; PNG after fence, visibility-aware reduced GI is approximate; not a quality/performance guarantee'},null,2);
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
