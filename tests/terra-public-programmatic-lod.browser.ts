import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { programmaticLodFixture } from './terra-public-programmatic-lod-fixture.ts';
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
 void (async()=>{
  const operations=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[],errors:string[]=[],renderers:TerraStaticGlbRenderer[]=[];
  const deadline=performance.now()+120000;let status='fail',message='',cleanupPending=false;
  const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{
   if(ms<=0)throw new Error(label+' deadline expired');const op=start();operations.add(op);
   void op.then(()=>operations.delete(op),()=>operations.delete(op));let timer=0;
   try{return await Promise.race([op,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(new Error(label+' timed out')),ms);})]);}
   finally{clearTimeout(timer);}
  };
  const compare=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{
   if(!a.length||a.length!==b.length)throw new Error('Capture dimensions');
   let max=0,changed=0,mirrored=0;
   for(let p=0;p<a.length;p+=4){let delta=0;for(let c=0;c<3;c++)delta=Math.max(delta,Math.abs(a[p+c]!-b[p+c]!));
    max=Math.max(max,delta);if(delta>2){changed++;if((p/4)%canvas.width>=canvas.width/2)mirrored++;}}
   return {max,changed,mirrored};
  };
  try{
   if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
   if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){status='skip';message='No adapter';return;}
   const f=1/Math.tan(.5),near=.1,far=1000;
   const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
   const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
   const directFrame={viewProjectionMatrix:projection,cameraPosition:[0,0,0] as const};
   const reports=[],modeFrames:Array<Record<string,{source:Uint8ClampedArray;reduced:Uint8ClampedArray}>>=[];
   for(const compact of [false,true]){
    const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',gpuLod:true,...(compact?{gpuLodCompaction:true as const}:{})});
    let renderer:TerraStaticGlbRenderer;
    try{renderer=await wait(()=>opening,'renderer');}catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
    renderers.push(renderer);renderer.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
    void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
    const frames:Record<string,{source:Uint8ClampedArray;reduced:Uint8ClampedArray}>={},results=[];
    for(const [label,x,intensity] of [['on',0,150],['off',0,0],['moved',20,150]] as const){
     await wait(()=>renderer.setProgrammaticScene(programmaticLodFixture(x,intensity)),label+' scene');
     if(renderer.activeDrawCount!==3)throw new Error(label+' expected 3 draws');
     renderer.render(directFrame);await wait(()=>renderer.device.queue.onSubmittedWorkDone(),label+' direct fence');
     const direct=await wait(capture,label+' direct');
     const lod=async(tolerance:number,previous:number|undefined)=>{
      let sample:typeof renderer.gpuLodDiagnostics=null;
      for(let i=0;i<120&&!sample;i++){
       const outcome=await wait(()=>renderer.renderWithGpuLod({viewFromWorld:identity,projectionFromView:projection,
        cameraPosition:[0,0,0],timestampSeconds:i/60,verticalFovRadians:1,nearPlane:near,pixelTolerance:tolerance}),label+' LOD');
       if(outcome.mode!=='gpu-indirect'||outcome.occluderDepthMode!=='disabled'||(compact?outcome.compacted!==true:outcome.compacted!==undefined))
        throw new Error(label+' unexpected mode: '+JSON.stringify(outcome));
       await wait(()=>renderer.device.queue.onSubmittedWorkDone(),label+' LOD fence');
       await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),label+' diagnostics');
       const next=renderer.gpuLodDiagnostics;
       if(next?.state==='available'&&next.frameId!==undefined&&(previous===undefined||next.frameId>previous))sample=next;
      }
      if(!sample||sample.state!=='available'||sample.visibleInstanceCount!==3||!sample.submittedTriangleInstances)
       throw new Error(label+' missing indirect: '+JSON.stringify(sample));
      return sample;
     };
     const source=await lod(.00001,undefined);
     if(source.visibleInstancesByLevel?.[0]!==3||source.visibleInstancesByLevel.slice(1).some(v=>v!==0))throw new Error(label+' source levels: '+JSON.stringify(source));
     const sourceImage=await wait(capture,label+' source capture'),parity=compare(direct,sourceImage);
     if(parity.changed)throw new Error(label+' direct/source mismatch: '+JSON.stringify(parity));
     const reduced=await lod(2000,source.frameId);
     if(!reduced.visibleInstancesByLevel?.slice(1).some(v=>v>0)||(reduced.submittedTriangleInstances??Infinity)>=(source.submittedTriangleInstances??0))
      throw new Error(label+' reduced indirect missing: '+JSON.stringify({source,reduced}));
     const reducedImage=await wait(capture,label+' reduced capture');frames[label]={source:sourceImage,reduced:reducedImage};
     results.push({label,source,reduced,parity});
    }
    const sourceOff=compare(frames.on!.source,frames.off!.source),reducedOff=compare(frames.on!.reduced,frames.off!.reduced);
    const sourceMoved=compare(frames.on!.source,frames.moved!.source),reducedMoved=compare(frames.on!.reduced,frames.moved!.reduced);
    for(const [name,effect] of [['source-off',sourceOff],['reduced-off',reducedOff],['source-moved',sourceMoved],['reduced-moved',reducedMoved]] as const)
      if(effect.changed<20||effect.mirrored<4)throw new Error(name+' light control failed: '+JSON.stringify(effect));
    await wait(()=>renderer.setProgrammaticScene(programmaticLodFixture()),'rollback baseline');
    renderer.render(directFrame);await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'baseline fence');
    const baseline=await wait(capture,'baseline PNG');
    renderer.render(directFrame,{directLights:[]});await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'explicit off fence');
    const explicitOff=await wait(capture,'explicit off PNG'),offParity=compare(explicitOff,frames.off!.source);
    if(offParity.changed)throw new Error('Zero scene point vs explicit off mismatch: '+JSON.stringify(offParity));
    const bad=programmaticLodFixture();bad.meshes[0]!.indices[0]=999;
    let rejected=false;try{await wait(()=>renderer.setProgrammaticScene(bad),'invalid scene');}catch(error){if(/timed out|deadline expired/.test(String(error)))throw error;rejected=true;}
    if(!rejected)throw new Error('Invalid index should reject');
    renderer.render(directFrame);await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'rollback fence');
    const rollback=compare(baseline,await wait(capture,'rollback PNG'));if(rollback.changed)throw new Error('Rollback changed scene: '+JSON.stringify(rollback));
    await wait(()=>renderer.setScene(createViewerAttributeAwareLodFixtureGlb()),'GLB swap');
    if(renderer.activeDrawCount!==2)throw new Error('GLB swap draw count: '+renderer.activeDrawCount);
    await wait(()=>renderer.setProgrammaticScene(programmaticLodFixture()),'programmatic restore');
    renderer.render(directFrame);await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'restore fence');
    const restored=compare(baseline,await wait(capture,'restore PNG'));if(restored.changed)throw new Error('GLB roundtrip changed scene: '+JSON.stringify(restored));
    modeFrames.push(frames);reports.push({compact,results,sourceOff,reducedOff,sourceMoved,reducedMoved,offParity,rollback,restored});
     await wait(() => renderer.dispose(), 'release canvas for next mode');
   }
   for(const kind of ['on','off','moved']){
    const source=compare(modeFrames[0]![kind]!.source,modeFrames[1]![kind]!.source),reduced=compare(modeFrames[0]![kind]!.reduced,modeFrames[1]![kind]!.reduced);
    if(source.changed||reduced.changed)throw new Error(kind+' legacy/compact mismatch: '+JSON.stringify({source,reduced}));
   }
   await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');
   if(errors.length)throw new Error(errors.join(' | '));
   status='pass';message=JSON.stringify({reports,scope:'one synthetic programmatic static OPAQUE scene; source/reduced indirect, not general quality or performance'},null,2);
  }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU: '+errors.join(' | '):'');}
  finally{
   for(const renderer of renderers)retirements.push(()=>renderer.dispose());
   const cleanup=settleLongBenchmarkCleanup([...operations],retirements,()=>{for(const renderer of renderers)renderer.device.destroy();});
   let timedOut=false;try{await wait(()=>cleanup,'cleanup',5000);}catch(error){cleanupPending=true;timedOut=/timed out/.test(String(error));status='fail';message+=' Cleanup: '+String(error);}
   const publish=()=>{output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;};
   publish();button.disabled=cleanupPending;
   if(timedOut)void cleanup.then(()=>{message+=' Late cleanup complete';publish();button.disabled=false;},error=>{message+=' Late cleanup failed: '+String(error);publish();});
  }
 })();
});
