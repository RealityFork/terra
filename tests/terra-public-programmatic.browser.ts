import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { programmaticGpuFixture } from './terra-public-programmatic-fixture.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve,reject)=>canvas.toBlob(value=>value?.size?resolve(value):reject(new Error('Capture unavailable')),'image/png'));
  const bitmap=await createImageBitmap(blob);
  try {
    if(bitmap.width!==canvas.width||bitmap.height!==canvas.height||!bitmap.width||!bitmap.height) throw new Error('Capture dimensions');
    const scratch=document.createElement('canvas');scratch.width=bitmap.width;scratch.height=bitmap.height;
    const ctx=scratch.getContext('2d',{willReadFrequently:true});if(!ctx)throw new Error('Readback unavailable');
    ctx.drawImage(bitmap,0,0);return ctx.getImageData(0,0,bitmap.width,bitmap.height).data;
  } finally {bitmap.close();}
}
button.addEventListener('click',()=>{
 button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';
 void(async()=>{
  const operations=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[],errors:string[]=[],renderers:TerraStaticGlbRenderer[]=[];
  const deadline=performance.now()+90000;let status='fail',message='',cleanupPending=false;
  const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{
   if(ms<=0)throw new Error(label+' deadline expired');const op=start();operations.add(op);
   void op.then(()=>operations.delete(op),()=>operations.delete(op));let timer=0;
   try{return await Promise.race([op,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(new Error(label+' timed out')),ms);})]);}
   finally{clearTimeout(timer);}
  };
  const diff=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{
   if(!a.length||a.length!==b.length)throw new Error('Capture size mismatch');
   let max=0,changed=0,left=0,right=0;
   for(let p=0;p<a.length;p+=4){let d=0;for(let c=0;c<3;c++)d=Math.max(d,Math.abs(a[p+c]!-b[p+c]!));
    max=Math.max(max,d);if(d>3){changed++;if((p/4)%canvas.width<canvas.width/2)left++;else right++;}}
   return {max,changed,left,right};
  };
  try{
   if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
   if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){status='skip';message='No adapter';return;}
   const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',gpuLod:true,directionalShadow:{mapSize:64}});
   let renderer:TerraStaticGlbRenderer;
   try{renderer=await wait(()=>opening,'renderer');}catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
   renderers.push(renderer);renderer.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
   void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
   const f=1/Math.tan(.5),near=.1,far=1000,a=far/(near-far),b=near*far/(near-far);
   const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,a,-1,0,0,b,0]);
   const view=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,-4,1]);
   const clip=new Float32Array([f,0,0,0,0,f,0,0,0,0,a,-1,0,0,b-4*a,4]);
   const frame={viewProjectionMatrix:clip,cameraPosition:[0,0,4] as const};
   const lodFrame={viewFromWorld:view,projectionFromView:projection,cameraPosition:[0,0,4] as const,timestampSeconds:1,verticalFovRadians:1,nearPlane:near,pixelTolerance:1};
   const shadowLight={direction:[0,0,1] as const,radiance:[2,2,2] as const};
   const image=async(label:string,lights?:[] | null)=>{
    if(lights===undefined)renderer.render(frame);else renderer.render(frame,{directLights:[]});
    await wait(()=>renderer.device.queue.onSubmittedWorkDone(),label+' fence');return wait(capture,label+' capture');
   };
   const input=programmaticGpuFixture(),pending=renderer.setProgrammaticScene(input);
   input.roots[0]!.setLocalMatrix(new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,2,0,1]));
   input.meshes[0]!.positions[0]=999;
   await wait(()=>pending,'snapshot scene');
   if(renderer.activeDrawCount!==2)throw new Error('Expected 2 programmatic draws: '+renderer.activeDrawCount);
   const initial=await image('initial');
   await wait(()=>renderer.setProgrammaticScene(programmaticGpuFixture()),'clean recommit');
   const clean=await image('clean'),snapshotParity=diff(initial,clean);
   if(snapshotParity.changed)throw new Error('Caller mutation changed snapshot: '+JSON.stringify(snapshotParity));
   const off=await image('light off',[]),lightEffect=diff(clean,off);
   if(lightEffect.left<100||lightEffect.right<100)throw new Error('Scene light missing in panels: '+JSON.stringify(lightEffect));
   await wait(()=>renderer.setProgrammaticScene(programmaticGpuFixture(0,20)),'move light');
   const moved=await image('moved light'),movedEffect=diff(clean,moved);
   if(movedEffect.left<100||movedEffect.right<100)throw new Error('Moved point has no effect: '+JSON.stringify(movedEffect));
   await wait(()=>renderer.setProgrammaticScene(programmaticGpuFixture(.5,0)),'move parent');
   const shifted=await image('shifted'),parentEffect=diff(clean,shifted);
   if(parentEffect.left<100||parentEffect.right<100)throw new Error('Parent did not move both children: '+JSON.stringify(parentEffect));
   const bad=programmaticGpuFixture();bad.meshes[0]!.indices[0]=999;
   let rejected=false;try{await wait(()=>renderer.setProgrammaticScene(bad),'invalid scene');}catch(error){if(/timed out|deadline expired/.test(String(error)))throw error;rejected=true;}
   if(!rejected)throw new Error('Invalid index should reject');
   const rollback=diff(shifted,await image('rollback'));if(rollback.changed)throw new Error('Invalid scene changed pixels: '+JSON.stringify(rollback));
   const lod=await wait(()=>renderer.renderWithGpuLod(lodFrame),'LOD fallback');
   if(lod.mode!=='direct-fallback'||lod.reason!=='scene has no reduced LODs')throw new Error('Unexpected irreducible LOD fallback '+JSON.stringify(lod));
   await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'LOD fallback fence');const lodParity=diff(shifted,await wait(capture,'LOD fallback capture'));
   if(lodParity.changed)throw new Error('LOD fallback differs '+JSON.stringify(lodParity));
   const shadow=await wait(()=>renderer.renderWithDirectionalShadow(frame,shadowLight),'directional shadow');
   if(shadow.mode!=='shadow')throw new Error('Unexpected directional shadow result '+JSON.stringify(shadow));
   await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'shadow fence');
   const shadowImage=await wait(capture,'shadow capture');if(!shadowImage.length)throw new Error('Empty shadow capture');
   await wait(()=>renderer.setScene(createViewerAttributeAwareLodFixtureGlb()),'GLB scene');
   if(renderer.activeDrawCount!==2)throw new Error('Expected 2 GLB draws');
   renderer.render(frame,{directLights:[{kind:'directional',light:{directionToLight:[0,0,1],irradiance:[4,4,4]}}]});
   await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'GLB fence');const glb=await wait(capture,'GLB capture'),glbEffect=diff(shifted,glb);
   if(glbEffect.changed<100)throw new Error('GLB scene produced no visible change: '+JSON.stringify(glbEffect));
   await wait(()=>renderer.setProgrammaticScene(programmaticGpuFixture(.5,0)),'restore programmatic scene');
   const restored=diff(shifted,await image('restored'));if(restored.changed)throw new Error('GLB roundtrip changed programmatic scene '+JSON.stringify(restored));
   const giCanvas=document.createElement('canvas');giCanvas.width=canvas.width;giCanvas.height=canvas.height;
   const giOpening=createTerraStaticGlbRenderer(giCanvas,{directLighting:'bounded',patchGi:{radius:3}});
   let gi:TerraStaticGlbRenderer;
   try{gi=await wait(()=>giOpening,'GI renderer');}catch(error){retirements.push(()=>giOpening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
   renderers.push(gi);gi.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
   void gi.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('GI device lost: '+info.message);});
   const giSource=programmaticGpuFixture();
   const giUnsupported={...giSource,materials:giSource.materials.map(material=>({...material,doubleSided:true}))};
   await wait(()=>gi.setProgrammaticScene(giUnsupported),'GI double-sided programmatic scene');
   if(gi.patchGiStatus.state!=='unsupported'||!/double.sided/i.test(gi.patchGiStatus.reason??''))throw new Error('GI status wrong: '+JSON.stringify(gi.patchGiStatus));
   let giRejected=false;try{await wait(()=>gi.renderWithPatchGi(frame,{directLights:[]}),'GI unsupported');}catch(error){if(/timed out|deadline expired/.test(String(error)))throw error;giRejected=true;}
   if(!giRejected)throw new Error('GI double-sided programmatic scene must reject');
   gi.render(frame);await wait(()=>gi.device.queue.onSubmittedWorkDone(),'GI direct recovery fence');
   await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');if(errors.length)throw new Error(errors.join(' | '));
   status='pass';message=JSON.stringify({snapshotParity,lightEffect,movedEffect,parentEffect,rollback,lod,lodParity,shadow,glbEffect,restored,giStatus:gi.patchGiStatus,
    scope:'one synthetic programmatic scene; PNG capture, not general fidelity or performance'},null,2);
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
