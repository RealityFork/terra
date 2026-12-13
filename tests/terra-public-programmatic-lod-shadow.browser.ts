import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { programmaticLodShadowFixture } from './terra-public-programmatic-lod-shadow-fixture.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(target:HTMLCanvasElement=canvas): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve,reject)=>target.toBlob(value=>value?.size?resolve(value):reject(new Error('Capture unavailable')),'image/png'));
  const bitmap=await createImageBitmap(blob);
  try {
    if(bitmap.width!==target.width||bitmap.height!==target.height||!bitmap.width||!bitmap.height) throw new Error('Capture dimensions');
    const scratch=document.createElement('canvas');scratch.width=bitmap.width;scratch.height=bitmap.height;
    const ctx=scratch.getContext('2d',{willReadFrequently:true});if(!ctx)throw new Error('Readback unavailable');
    ctx.drawImage(bitmap,0,0);return ctx.getImageData(0,0,bitmap.width,bitmap.height).data;
  } finally {bitmap.close();}
}
button.addEventListener('click',()=>{
 button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';
 void(async()=>{
  const operations=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[],errors:string[]=[],renderers:TerraStaticGlbRenderer[]=[];
  const deadline=performance.now()+120000;let status='fail',message='',cleanupPending=false;
  const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{
   if(ms<=0)throw new Error(label+' deadline expired');const op=start();operations.add(op);void op.then(()=>operations.delete(op),()=>operations.delete(op));let timer=0;
   try{return await Promise.race([op,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(new Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}
  };
  const diff=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{if(!a.length||a.length!==b.length)throw new Error('capture size');let max=0,changed=0;
   for(let i=0;i<a.length;i+=4){let d=0;for(let c=0;c<3;c++)d=Math.max(d,Math.abs(a[i+c]!-b[i+c]!));max=Math.max(max,d);if(d>3)changed++;}return {max,changed};};
  const linear=(v:number)=>{const x=v/255;return x<=.04045?x/12.92:Math.pow((x+.055)/1.055,2.4);};
  const roi=(brighter:Uint8ClampedArray,darker:Uint8ClampedArray,from:number,to:number)=>{let dark=0,lit=0,max=0,count=0;
   for(let y=Math.floor(canvas.height*.46);y<Math.floor(canvas.height*.54);y++)
    for(let x=Math.floor(canvas.width*from);x<Math.floor(canvas.width*to);x++){
     const i=(y*canvas.width+x)*4,d=linear(brighter[i]!)-linear(darker[i]!);
     if(linear(brighter[i]!)>.015)lit++;if(d>.01)dark++;max=Math.max(max,d);count++;}
   return {dark,lit,max,count};
  };
  try{
   if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
   if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){status='skip';message='No adapter';return;}
   const f=1/Math.tan(.5),near=.1,far=1000;
   const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
   const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
   const frame={viewProjectionMatrix:projection,cameraPosition:[0,0,0] as const};
   const lodFrame={viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0] as const,timestampSeconds:1,verticalFovRadians:1,nearPlane:near,pixelTolerance:.00001};
   const light={direction:[1.6,0,1] as const,radiance:[1,1,1] as const};
   const explicit=[{kind:'directional' as const,light:{directionToLight:light.direction,irradiance:light.radiance}}];
   const make=async(target:HTMLCanvasElement,options:Parameters<typeof createTerraStaticGlbRenderer>[1])=>{
    const opening=createTerraStaticGlbRenderer(target,options);let renderer:TerraStaticGlbRenderer;
    try{renderer=await wait(()=>opening,'renderer');}catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
    renderers.push(renderer);renderer.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
    void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});return renderer;
   };
   const image=async(renderer:TerraStaticGlbRenderer,target:HTMLCanvasElement,label:string)=>{
    await wait(()=>renderer.device.queue.onSubmittedWorkDone(),label+' fence');return wait(()=>capture(target),label+' PNG');};
   const reducedImages:Uint8ClampedArray[]=[],reports=[];
   for(const compact of [false,true]){
    const renderer=await make(canvas,{directLighting:'bounded',gpuLod:true,directionalShadow:{mapSize:512},...(compact?{gpuLodCompaction:true as const}:{})});
    await wait(()=>renderer.setProgrammaticScene(programmaticLodShadowFixture()),'scene');
    if(renderer.activeDrawCount!==4)throw new Error('Expected 4 draws');
    renderer.render(frame);const point=await image(renderer,canvas,'point');
    renderer.render(frame,{directLights:explicit});const directional=await image(renderer,canvas,'directional');
    const lightDistinct=diff(point,directional);if(lightDistinct.changed<200)throw new Error('Scene point and explicit directional indistinguishable: '+JSON.stringify(lightDistinct));
    const shadowResult=await wait(()=>renderer.renderWithDirectionalShadow(frame,light),'source shadow');
    if(shadowResult.mode!=='shadow')throw new Error('Source shadow unsupported: '+JSON.stringify(shadowResult));
    const sourceShadow=await image(renderer,canvas,'source shadow');
    const getLod=async(tolerance:number,previous:number|undefined)=>{
     let sample:typeof renderer.gpuLodDiagnostics=null;
     for(let i=0;i<120&&!sample;i++){
      const result=await wait(()=>renderer.renderWithGpuLodAndDirectionalShadow({...lodFrame,timestampSeconds:i/60,pixelTolerance:tolerance},light),'combined');
      if(result.mode!=='gpu-indirect-shadow'||result.shadowCasterGeometry!=='source'||result.occluderDepthMode!=='disabled'||
       (compact?result.compacted!==true:result.compacted!==undefined))throw new Error('Unexpected combined mode: '+JSON.stringify(result));
      await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'combined fence');
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'indirect delivery');
      const next=renderer.gpuLodDiagnostics;
      if(next?.state==='available'&&next.frameId!==undefined&&(previous===undefined||next.frameId>previous))sample=next;
     }
     if(!sample||sample.state!=='available'||sample.visibleInstanceCount!==4||!sample.submittedTriangleInstances)
       throw new Error('Missing indirect draws: '+JSON.stringify(sample));
     return sample;
    };
    const source=await getLod(.00001,undefined);
    if(source.visibleInstancesByLevel?.[0]!==4||source.visibleInstancesByLevel.slice(1).some(v=>v!==0))throw new Error('Expected source levels '+JSON.stringify(source));
    const combinedSource=await image(renderer,canvas,'combined source'),sourceParity=diff(sourceShadow,combinedSource);
    if(sourceParity.changed)throw new Error('Standalone/source combined mismatch '+JSON.stringify(sourceParity));
    const reduced=await getLod(2000,source.frameId);
    if(!reduced.visibleInstancesByLevel?.slice(1).some(v=>v>0)||(reduced.submittedTriangleInstances??Infinity)>=(source.submittedTriangleInstances??0))
      throw new Error('Reduced indirect missing '+JSON.stringify({source,reduced}));
    const reducedImage=await image(renderer,canvas,'combined reduced');reducedImages.push(reducedImage);
    await wait(()=>renderer.setProgrammaticScene(programmaticLodShadowFixture(true)),'same-fit caster off');
    const offResult=await wait(()=>renderer.renderWithDirectionalShadow(frame,light),'caster off shadow');
    if(offResult.mode!=='shadow')throw new Error('Caster-off shadow fallback '+JSON.stringify(offResult));
    const off=await image(renderer,canvas,'caster off');
    const shadowRoi=roi(off,sourceShadow,.225,.245),outside=roi(off,sourceShadow,.15,.19);
    const reducedShadowRoi=roi(off,reducedImage,.225,.245),reducedOutside=roi(off,reducedImage,.15,.19);
    if(shadowRoi.lit<4||shadowRoi.dark<4||outside.lit<4||outside.dark!==0||
       reducedShadowRoi.lit<4||reducedShadowRoi.dark<4||reducedOutside.lit<4||reducedOutside.dark!==0)
      throw new Error('Caster shadow ROI/outside failed '+JSON.stringify({shadowRoi,outside,reducedShadowRoi,reducedOutside}));
    reports.push({compact,source,reduced,sourceParity,lightDistinct,shadowRoi,outside,reducedShadowRoi,reducedOutside});
     await wait(() => renderer.dispose(), 'release canvas for next mode');
   }
   const compactParity=diff(reducedImages[0]!,reducedImages[1]!);
   if(compactParity.changed)throw new Error('Legacy/compact mismatch '+JSON.stringify(compactParity));
   const earlyCanvas=document.createElement('canvas');earlyCanvas.width=canvas.width;earlyCanvas.height=canvas.height;
   const early=await make(earlyCanvas,{directLighting:'bounded',gpuLod:true,directionalShadow:{mapSize:64,maxCasterBytes:36}});
   await wait(()=>early.setProgrammaticScene(programmaticLodShadowFixture()),'early scene');
   early.render(frame);const point=await image(early,earlyCanvas,'early point');
   const earlyResult=await wait(()=>early.renderWithGpuLodAndDirectionalShadow(lodFrame,light),'early budget');
   if(earlyResult.mode!=='direct-fallback'||!/budget|limit/i.test(earlyResult.reason??''))throw new Error('Expected early caster-budget fallback '+JSON.stringify(earlyResult));
   const earlyParity=diff(point,await image(early,earlyCanvas,'early fallback'));
   if(earlyParity.changed)throw new Error('Early fallback not scene point '+JSON.stringify(earlyParity));
   const lateCanvas=document.createElement('canvas');lateCanvas.width=canvas.width;lateCanvas.height=canvas.height;
   const late=await make(lateCanvas,{directLighting:'bounded',gpuLod:true,maxGpuLodBytes:1,directionalShadow:{mapSize:512}});
   await wait(()=>late.setProgrammaticScene(programmaticLodShadowFixture()),'late scene');
   const lateRefResult=await wait(()=>late.renderWithDirectionalShadow(frame,light),'late source shadow');
   if(lateRefResult.mode!=='shadow')throw new Error('Late reference shadow failed');
   const lateReference=await image(late,lateCanvas,'late reference');
   const lateResult=await wait(()=>late.renderWithGpuLodAndDirectionalShadow(lodFrame,light),'late budget');
   if(lateResult.mode!=='shadow-fallback'||lateResult.shadowCasterGeometry!=='source'||!/budget|limit/i.test(lateResult.reason??''))
     throw new Error('Expected late shadowed LOD-budget fallback '+JSON.stringify(lateResult));
   const lateParity=diff(lateReference,await image(late,lateCanvas,'late fallback'));
   if(lateParity.changed)throw new Error('Late fallback not explicit shadow '+JSON.stringify(lateParity));
   await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');if(errors.length)throw new Error(errors.join(' | '));
   status='pass';message=JSON.stringify({reports,compactParity,earlyResult,earlyParity,lateResult,lateParity,
    scope:'one synthetic programmatic OPAQUE scene, source caster and reduced color; PNG after fence, not general quality or performance'},null,2);
  }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU: '+errors.join(' | '):'');}
  finally{
   for(const renderer of renderers)retirements.push(()=>renderer.dispose());
   const cleanup=settleLongBenchmarkCleanup([...operations],retirements,()=>{for(const renderer of renderers)renderer.device.destroy();});
   let timedOut=false;try{await wait(()=>cleanup,'cleanup',5000);}catch(error){cleanupPending=true;timedOut=/timed out/.test(String(error));status='fail';message+=' Cleanup: '+String(error);}
   const publish=()=>{output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;};publish();button.disabled=cleanupPending;
   if(timedOut)void cleanup.then(()=>{message+=' Late cleanup complete';publish();button.disabled=false;},error=>{message+=' Late cleanup failed: '+String(error);publish();});
  }
 })();
});
